"""USAF-1951 target evaluation with the multi-scale model.

The 2400x2400 target is zero-padded onto a 4K canvas; POH and reconstruction
are computed at 4K, then cropped back for metrics.

Note: global PSNR is inflated by the black background; use *_content.txt.

Output: phase maps, reconstructions, comparison figures, and
psnr/ssim/content/diagnostics/time txt files.
"""

import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

import model as model
import tools
from ASM import ASM_Band_limit


# ------------------- config -------------------
# target image
IMG_PATH = r"D:\data\py\usaf_2400\usaf_2400.png"
IMG_FALLBACK_NAMES = ("usaf_2400.png",)

# native grid, divisible by 8
GRID_WIDTH, GRID_HEIGHT = 2400, 2400


# 4K canvas: zero-pad -> POH -> crop back after reconstruction
PAD_TO_CANVAS = True
CANVAS_WIDTH, CANVAS_HEIGHT = 3840, 2160   # divisible by 8
FIT_MODE = "contain"   # contain = scale to fit; native = keep native size


# grayscale target has identical channels; pick by wavelength
WAVELENGTH_TO_CHANNEL = {473: 0, 532: 1, 660: 2}
CONVERT = False            # no sRGB->linear
AUTO_CROP_BLACK = False    # crop black border first
BLACK_LEVEL = 8            # black threshold

PITCH_VALUES = [3.6e-6, 3.74e-6]
WAVELENGTHS = [660e-9, 532e-9, 473e-9]
Z_MIN_MM, Z_MAX_MM, Z_STEP_MM = 180, 230, 1

# extra decoder scales, same as training
EXTRA_SCALES = (4, 2)

SAVE_MODE = "list"           # all / list / none
SAVE_Z_MM = [180, 200, 220]  # depths saved in list mode
SAVE_COMPARE = True          # save comparison figure
ZOOM_FRACTION = 0.25         # center zoom
MAX_COMPARE_WIDTH = 3600     # max compare width
CONTENT_METRIC = True        # bright-region metrics
CONTENT_THRESHOLD = 0.5      # bright threshold
PATTERN_DIAGNOSTIC = True    # pattern diagnostics

MODEL_PATH = "./model_pth_saved/p_antennanet.pth"
OUT_DIR = "usaf_out_multiscale_4kpad"
TAG = "usaf_multiscale_4kpad"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ----------------------------------------------------


def place_on_canvas(image, fit_mode=None, canvas_w=None, canvas_h=None):
    """Place the target on the zero-padded canvas; returns (canvas, rect).
    """
    fit_mode = FIT_MODE if fit_mode is None else fit_mode
    canvas_w = CANVAS_WIDTH if canvas_w is None else canvas_w
    canvas_h = CANVAS_HEIGHT if canvas_h is None else canvas_h
    height, width = image.shape[-2:]
    if fit_mode == "contain":
        scale = min(canvas_h / height, canvas_w / width)
        new_h = max(1, int(round(height * scale)))
        new_w = max(1, int(round(width * scale)))
        if (new_h, new_w) != (height, width):
            image = cv2.resize(image, (new_w, new_h),
                               interpolation=cv2.INTER_AREA)
    elif fit_mode == "native":
        new_h, new_w = height, width
        if new_h > canvas_h or new_w > canvas_w:
            raise ValueError(
                f"FIT_MODE='native' requires the target ({new_h}x{new_w}) to "
                f"fit the canvas ({canvas_h}x{canvas_w}); use 'contain' or "
                "enlarge CANVAS_HEIGHT/CANVAS_WIDTH.")
    else:
        raise ValueError(f"unknown FIT_MODE: {fit_mode!r}")

    top = (canvas_h - new_h) // 2
    left = (canvas_w - new_w) // 2
    canvas = np.zeros((canvas_h, canvas_w), dtype=image.dtype)
    canvas[top:top + new_h, left:left + new_w] = image
    return canvas, (top, left, new_h, new_w)


def crop_to_rect(tensor, rect):
    """Crop back to the target rect."""
    top, left, height, width = rect
    return tensor[..., top:top + height, left:left + width]


def resolve_image_path():
    """Resolve the target image."""
    if os.path.isfile(IMG_PATH):
        return IMG_PATH
    here = os.path.dirname(os.path.abspath(__file__))
    for name in IMG_FALLBACK_NAMES:
        for candidate in (
            os.path.join(here, name),
            os.path.join(here, "usaf_2400", name),
        ):
            if os.path.isfile(candidate):
                return candidate
    raise FileNotFoundError(
        f"target image not found: {IMG_PATH}, and none of {IMG_FALLBACK_NAMES} "
        f"exists in {here} or its usaf_2400 subdirectory"
    )


def resolve_model_path(path=MODEL_PATH):
    """Resolve the weights path; raise a clear error if missing."""
    if os.path.isfile(path):
        return path
    here = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.join(here, os.path.basename(path).lstrip("./"))
    if os.path.isfile(candidate):
        return candidate
    raise FileNotFoundError(
        f"weights not found: {path}\n"
        "train with train.py first, or point MODEL_PATH at an existing "
        "checkpoint;\n"
        "the multi-scale operators add no parameters, so a single-scale "
        "checkpoint also loads (same state_dict keys)."
    )


def load_intensity(path, channel, width, height, convert):
    """Load an image and normalize it to an intensity map in [0, 1]."""
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"cv2 could not read image: {path}")
    gray = cv2.split(image)[channel] if image.ndim == 3 else image

    if AUTO_CROP_BLACK:
        rows = np.where((gray > BLACK_LEVEL).any(axis=1))[0]
        cols = np.where((gray > BLACK_LEVEL).any(axis=0))[0]
        if rows.size and cols.size:
            gray = gray[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    gray = cv2.resize(gray, (width, height))
    gray = gray / 255.0
    if convert:
        gray = tools.srgb_to_lin(gray)
    return gray


def intensity_to_amp(intensity):
    """Intensity -> amplitude tensor (1, 1, H, W)."""
    tensor = torch.from_numpy(intensity).to(DEVICE).float()
    return torch.sqrt(torch.clamp(tensor, min=0.0)).view(
        1,
        1,
        intensity.shape[0],
        intensity.shape[1],
    )


def psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse < 1.0e-10:
        return 100
    return 20 * np.log10(1.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    return ssim(img1, img2, data_range=img1.max() - img1.min())


def compute_masked_ssim(img1, img2):
    """SSIM on the bright region."""
    return ssim(img1, img2, data_range=1.0, win_size=7)



WARMUP_ITERATIONS = 3



def timed_poh(build_inputs, run_network):
    """Return (output, total ms, condition-encoding ms)."""
    if torch.cuda.is_available():
        start_event = torch.cuda.Event(enable_timing=True)
        mid_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        net_inputs = build_inputs()
        mid_event.record()
        output = run_network(*net_inputs)
        end_event.record()
        torch.cuda.synchronize()
        return (
            output,
            start_event.elapsed_time(end_event),
            start_event.elapsed_time(mid_event),
        )

    start = time.perf_counter()
    net_inputs = build_inputs()
    mid = time.perf_counter()
    output = run_network(*net_inputs)
    end = time.perf_counter()
    return output, (end - start) * 1000.0, (mid - start) * 1000.0



LABEL_HEIGHT = 46


def _to_u8(image):
    return np.uint8(np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0) * 255.0)


def _titled_panel(image, text):

    raw = _to_u8(image)
    label = np.zeros((LABEL_HEIGHT, raw.shape[1]), dtype=np.uint8)
    scale = max(0.6, raw.shape[1] / 1600.0)
    cv2.putText(
        label,
        text,
        (12, int(LABEL_HEIGHT * 0.72)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        255,
        2,
        cv2.LINE_AA,
    )
    return np.concatenate([label, raw], axis=0)


def _hstack(panels, separator=4):
    pieces = []
    for index, panel in enumerate(panels):
        if index:
            pieces.append(
                np.full((panel.shape[0], separator), 255, dtype=np.uint8)
            )
        pieces.append(panel)
    return np.concatenate(pieces, axis=1)


def _vstack(rows, separator=4):
    width = rows[0].shape[1]
    pieces = []
    for index, row in enumerate(rows):
        if index:
            pieces.append(np.full((separator, width), 255, dtype=np.uint8))
        pieces.append(row)
    return np.concatenate(pieces, axis=0)


def build_compare_image(
    target_intensity,
    recon_intensity,
    phase_norm,
    title,
    zoom_fraction=ZOOM_FRACTION,
):

    images = [target_intensity, recon_intensity, phase_norm]
    names = ["Target (intensity)", "Reconstruction", "POH phase"]

    top_row = _hstack(
        [
            _titled_panel(image, f"{name}  |  {title}")
            for image, name in zip(images, names)
        ]
    )

    height, width = np.asarray(target_intensity).shape[-2:]
    crop_h = max(8, int(round(height * zoom_fraction)))
    crop_w = max(8, int(round(width * zoom_fraction)))
    top = (height - crop_h) // 2
    left = (width - crop_w) // 2

    # crop back to the first row's size
    bottom_row = _hstack(
        [
            _titled_panel(
                cv2.resize(
                    np.asarray(image, dtype=np.float32)[
                        top:top + crop_h,
                        left:left + crop_w,
                    ],
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                ),
                f"{name}  |  center {int(zoom_fraction * 100)}%",
            )
            for image, name in zip(images, names)
        ]
    )

    montage = _vstack([top_row, bottom_row], separator=6)
    if montage.shape[1] > MAX_COMPARE_WIDTH:
        scale = MAX_COMPARE_WIDTH / montage.shape[1]
        montage = cv2.resize(
            montage,
            (
                MAX_COMPARE_WIDTH,
                max(1, int(round(montage.shape[0] * scale))),
            ),
            interpolation=cv2.INTER_AREA,
        )
    return montage


# main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    image_path = resolve_image_path()
    model_path = resolve_model_path()

    if PAD_TO_CANVAS:
        work_w, work_h = CANVAS_WIDTH, CANVAS_HEIGHT
    else:
        work_w, work_h = GRID_WIDTH, GRID_HEIGHT
    for _size, _name in ((work_w, "width"), (work_h, "height")):
        if _size % 8 != 0:
            raise ValueError(
                f"working {_name} {_size} must be divisible by 8 "
                "(the network has three stride-2 down-samplings).")
    if PAD_TO_CANVAS:
        rect_probe = place_on_canvas(
            np.zeros((GRID_HEIGHT, GRID_WIDTH), dtype=np.float32))[1]
    else:
        rect_probe = (0, 0, GRID_HEIGHT, GRID_WIDTH)

    distance_values = [
        value * 1e-3
        for value in range(Z_MIN_MM, Z_MAX_MM + 1, Z_STEP_MM)
    ]
    save_z_set = {round(value) for value in SAVE_Z_MM}

    psnr_filename = f"psnr_values_{TAG}.txt"
    ssim_filename = f"ssim_values_{TAG}.txt"
    psnr_content_filename = (
        f"psnr_values_{TAG}_content.txt"
    )
    ssim_content_filename = (
        f"ssim_values_{TAG}_content.txt"
    )
    diagnostic_filename = f"diagnostics_{TAG}.txt"
    time_filename = f"time_values_{TAG}.txt"

    for name in (
        psnr_filename,
        ssim_filename,
        psnr_content_filename,
        ssim_content_filename,
    ):
        with open(name, "w"):
            pass
    if PATTERN_DIAGNOSTIC:
        with open(diagnostic_filename, "w") as file:
            file.write(
                "Pattern diagnostics (USAF target, multi-scale propagation)\n"
                + "extra_scales  : decoder scales that additionally apply the\n"
                + "                same analytic H(z, lambda); () = single scale\n"
                + "pedestal_dark : mean reconstruction amplitude over the\n"
                + "                target's black background (ideal value 0)\n"
                + "bright_mean   : mean reconstruction amplitude over the\n"
                + "                target's bright bars (ideal value 1)\n"
                + "bright_ratio  : fraction of pixels classified as bright\n"
                + "-" * 60 + "\n"
            )
    open(time_filename, "w").close()

    print("=" * 70)
    print(
        "AntennaNet (no mask, no residual phase, MULTI-SCALE propagation) "
        "x USAF-1951 resolution target"
    )
    print(f"  image      : {image_path}")
    print(f"  weights    : {model_path}")
    print(f"  extra scales: {EXTRA_SCALES}  (8 = bottleneck, always on)")
    if PAD_TO_CANVAS:
        print(
            f"  4K canvas  : {CANVAS_WIDTH} x {CANVAS_HEIGHT} "
            f"(FIT_MODE={FIT_MODE})  ->  working size {work_w} x {work_h}"
        )
        print(
            f"  target rect: rows {rect_probe[0]}..{rect_probe[0] + rect_probe[2] - 1}, "
            f"cols {rect_probe[1]}..{rect_probe[1] + rect_probe[3] - 1}  "
            f"({rect_probe[2]} x {rect_probe[3]})  <- metrics are computed in this rect"
        )
    else:
        print(f"  work size  : {work_w} x {work_h}  (PAD_TO_CANVAS=False, native)")
    print(f"  pitches    : {[round(value * 1e6, 2) for value in PITCH_VALUES]} um")
    print(
        "  wavelengths: "
        f"{[int(round(value * 1e9)) for value in WAVELENGTHS]} nm"
    )
    print(f"  distances  : {Z_MIN_MM}~{Z_MAX_MM} mm step {Z_STEP_MM} mm")
    print(f"  save mode  : {SAVE_MODE} {SAVE_Z_MM if SAVE_MODE == 'list' else ''}")
    print(f"  output dir : {OUT_DIR}")
    print("=" * 70)

    net = model.MainNet(
        in_channels=1,
        pitch=PITCH_VALUES[0],
        extra_scales=EXTRA_SCALES,
    )
    net.load_state_dict(torch.load(model_path, map_location=DEVICE))
    net.to(DEVICE)
    net.eval()

    total_params = sum(p.numel() for p in net.parameters())
    print(
        f"  params     : {total_params:,}  "
        f"({len(net.state_dict())} state_dict keys)"
    )
    print("=" * 70)

    all_poh_times = []
    all_cond_times = []
    psnr_values = []
    ssim_values = []

    with torch.no_grad():
        warm_amp = torch.zeros(
            (1, 1, work_h, work_w),
            dtype=torch.float32,
            device=DEVICE,
        )
        for _ in range(WARMUP_ITERATIONS):
            timed_poh(
                lambda: (torch.complex(warm_amp, torch.zeros_like(warm_amp)),),
                lambda x: net(
                    x,
                    wavelength=WAVELENGTHS[0],
                    z=distance_values[0],
                    pitch=PITCH_VALUES[0],
                ),
            )
        if DEVICE == "cuda":
            torch.cuda.synchronize()

    for pitch_value in PITCH_VALUES:
        for wavelength in WAVELENGTHS:
            wl_nm = int(round(wavelength * 1e9))
            channel = WAVELENGTH_TO_CHANNEL[wl_nm]

            # load and place on the 4K canvas
            input_native = load_intensity(
                path=image_path,
                channel=channel,
                width=GRID_WIDTH,
                height=GRID_HEIGHT,
                convert=CONVERT,
            )
            if PAD_TO_CANVAS:
                input_image, RECT = place_on_canvas(input_native)
            else:
                input_image = input_native
                RECT = (0, 0, GRID_HEIGHT, GRID_WIDTH)
            target_amp = intensity_to_amp(input_image)
            # metric target = target region on canvas
            target_amp_np = crop_to_rect(
                target_amp, RECT).cpu().numpy().squeeze()

            target_vis = (
                tools.lin_to_srgb(input_image) if CONVERT else input_image
            )
            target_vis_rect = crop_to_rect(target_vis, RECT)
            cv2.imwrite(
                os.path.join(OUT_DIR, f"{TAG}_target_{wl_nm}nm.png"),
                _to_u8(target_vis_rect),
            )

            if CONTENT_METRIC:
                content_mask = target_amp_np >= CONTENT_THRESHOLD
                content_count = int(content_mask.sum())
                print(
                    f"[{wl_nm} nm] content pixels (bright region) "
                    f"{content_count} / {target_amp_np.size} "
                    f"({100.0 * content_count / target_amp_np.size:.2f}%)"
                )

            psnr_values_wavelength = []
            ssim_values_wavelength = []
            prefix = f"p{pitch_value * 1e6:.2f}_{wl_nm}nm"

            for z in tqdm(distance_values, desc=f"{prefix}"):
                z_mm = int(round(z * 1000))
                with torch.no_grad():
                    def _build_inputs():
                        return (
                            torch.complex(
                                target_amp,
                                torch.zeros_like(target_amp),
                            ),
                        )

                    holo_phase, poh_time_ms, cond_time_ms = timed_poh(
                        _build_inputs,
                        lambda x: net(x, wavelength, z, pitch=pitch_value),
                    )
                all_poh_times.append(poh_time_ms)
                all_cond_times.append(cond_time_ms)

                with open(time_filename, "a") as file:
                    file.write(
                        f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                        f"{z * 1000:.2f}mm: {poh_time_ms:.2f} ms\n"
                    )

                # phase at the working size
                phase_norm = (
                    (holo_phase.squeeze() + torch.pi) % (2.0 * torch.pi)
                ) / (2.0 * torch.pi)
                phase_np = phase_norm.cpu().numpy()
                # cropped phase for the comparison figure
                phase_rect_np = crop_to_rect(phase_norm, RECT).cpu().numpy()

                slm_complex = torch.complex(
                    torch.cos(holo_phase),
                    torch.sin(holo_phase),
                )
                recon_complex = ASM_Band_limit(
                    uin=slm_complex,
                    z=-z,
                    lamda=wavelength,
                    pitch=pitch_value,
                    bandlimit="limit",
                    cut="cut",
                )
                # reconstruct at working size, then crop
                recon_amp = crop_to_rect(
                    torch.abs(recon_complex), RECT).squeeze().cpu().numpy()
                recon_intensity = recon_amp * recon_amp
                recon_intensity = recon_intensity / max(
                    recon_intensity.max(),
                    1e-12,
                )

                psnrr = psnr(recon_amp, target_amp_np)
                ssim_value = compute_ssim(recon_amp, target_amp_np)
                psnr_values_wavelength.append(psnrr)
                ssim_values_wavelength.append(ssim_value)

                with open(psnr_filename, "a") as file:
                    file.write(
                        f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                        f"{z * 1000:.2f}mm: PSNR = {psnrr:.4f} dB\n"
                    )
                with open(ssim_filename, "a") as file:
                    file.write(
                        f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                        f"{z * 1000:.2f}mm: SSIM = {ssim_value:.4f}\n"
                    )

                if CONTENT_METRIC and content_count > 0:
                    psnr_content = psnr(
                        recon_amp[content_mask],
                        target_amp_np[content_mask],
                    )
                    ssim_content = compute_masked_ssim(
                        recon_amp[content_mask],
                        target_amp_np[content_mask],
                    )
                    with open(psnr_content_filename, "a") as file:
                        file.write(
                            f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                            f"{z * 1000:.2f}mm: PSNR = {psnr_content:.4f} dB\n"
                        )
                    with open(ssim_content_filename, "a") as file:
                        file.write(
                            f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                            f"{z * 1000:.2f}mm: SSIM = {ssim_content:.4f}\n"
                        )

                if PATTERN_DIAGNOSTIC and content_count > 0:
                    dark_mask = ~content_mask
                    pedestal_dark = (
                        float(recon_amp[dark_mask].mean())
                        if dark_mask.any()
                        else 0.0
                    )
                    with open(diagnostic_filename, "a") as file:
                        file.write(
                            f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                            f"{z * 1000:.2f}mm: "
                            f"pedestal_dark={pedestal_dark:.4f}, "
                            f"bright_mean={float(recon_amp[content_mask].mean()):.4f}, "
                            f"bright_ratio={content_count / target_amp_np.size:.4f}\n"
                        )

                print(
                    f"wavelength: {wl_nm}nm, z: {z * 1000:.1f}mm, "
                    f"psnr: {psnrr:.4f}, ssim: {ssim_value:.4f}"
                )

                should_save = (
                    SAVE_MODE == "all"
                    or (SAVE_MODE == "list" and z_mm in save_z_set)
                )
                if should_save:
                    cv2.imwrite(
                        os.path.join(
                            OUT_DIR,
                            f"{TAG}_phase_{prefix}_{z_mm}mm.png",
                        ),
                        _to_u8(phase_np),
                    )
                    cv2.imwrite(
                        os.path.join(
                            OUT_DIR,
                            f"{TAG}_recon_{prefix}_{z_mm}mm.png",
                        ),
                        _to_u8(recon_intensity),
                    )
                    if SAVE_COMPARE:
                        montage = build_compare_image(
                            target_intensity=target_vis_rect,
                            recon_intensity=recon_intensity,
                            phase_norm=phase_rect_np,
                            title=(
                                f"pitch={pitch_value * 1e6:.2f}um, "
                                f"{wl_nm}nm, z={z_mm}mm, "
                                f"PSNR={psnrr:.2f}dB, "
                                f"extra={EXTRA_SCALES}"
                            ),
                        )
                        cv2.imwrite(
                            os.path.join(
                                OUT_DIR,
                                f"{TAG}_compare_{prefix}_{z_mm}mm.png",
                            ),
                            montage,
                        )

            psnr_values.append(psnr_values_wavelength)
            ssim_values.append(ssim_values_wavelength)

    if all_poh_times:
        total_mean = sum(all_poh_times) / len(all_poh_times)
        total_std = (
            sum((value - total_mean) ** 2 for value in all_poh_times)
            / len(all_poh_times)
        ) ** 0.5
        cond_mean = (
            sum(all_cond_times) / len(all_cond_times)
            if all_cond_times
            else 0.0
        )
        with open(time_filename, "a") as time_file:
            time_file.write("-" * 60 + "\n")
            time_file.write(
                "Scope: condition encoding + input assembly + network forward\n"
            )
            time_file.write(
                f"Average total POH time: {total_mean:.2f} ms "
                f"(std {total_std:.2f} ms)\n"
            )
            time_file.write(
                f"Average condition-encoding part: {cond_mean:.2f} ms\n"
            )
            time_file.write(
                f"Average network forward part: {total_mean - cond_mean:.2f} ms\n"
            )
        print(
            f"\nAverage total POH time: {total_mean:.2f} ms "
            f"(condition encoding {cond_mean:.2f} ms, "
            f"network {total_mean - cond_mean:.2f} ms)"
        )

    z_values = np.array(distance_values) * 1000
    combinations = [
        (pitch_value, wavelength)
        for pitch_value in PITCH_VALUES
        for wavelength in WAVELENGTHS
    ]
    colors = ["r", "g", "b"]

    # annotate the setting
    regime = (
        f"4K canvas {CANVAS_WIDTH}x{CANVAS_HEIGHT} -> crop "
        f"{rect_probe[3]}x{rect_probe[2]}, extra scales {EXTRA_SCALES}"
        if PAD_TO_CANVAS
        else f"native {GRID_WIDTH}x{GRID_HEIGHT}, extra scales {EXTRA_SCALES}"
    )
    base_title = "AntennaNet (no residual, no mask, multi-scale) - USAF target"

    for values, ylabel, title, ylim, filename in (
        (
            psnr_values,
            "PSNR (dB)",
            f"{base_title}\n{regime}",
            (10, 30),
            f"{TAG}_psnr_vs_distance.png",
        ),
        (
            ssim_values,
            "SSIM",
            f"{base_title}\n{regime}",
            (0, 1),
            f"{TAG}_ssim_vs_distance.png",
        ),
    ):
        plt.figure(figsize=(10, 6))
        for index, values_one in enumerate(values):
            pitch_value, wavelength = combinations[index]
            plt.plot(
                z_values,
                values_one,
                marker="o",
                color=colors[index % len(colors)],
                label=(
                    f"{pitch_value * 1e6:.2f} um, "
                    f"{int(round(wavelength * 1e9))} nm"
                ),
            )
        plt.title(title)
        plt.xlabel("Distance (mm)")
        plt.ylabel(ylabel)
        plt.ylim(*ylim)
        if ylim == (10, 30):
            plt.yticks(np.arange(0, 31, 5))
        plt.legend(loc="lower left", fontsize=17, markerscale=1.2)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, filename), dpi=150)
    plt.show()

    print(f"\nMetrics written to: {psnr_filename} / {ssim_filename}")
    if CONTENT_METRIC:
        print(
            "Bright-region metrics: "
            f"{psnr_content_filename} / {ssim_content_filename}"
        )
    if PATTERN_DIAGNOSTIC:
        print(f"Pattern diagnostics: {diagnostic_filename}")
    print(f"Figures and reconstruction images: {OUT_DIR}/")


if __name__ == "__main__":
    main()
