"""Single image placed in one half of the 4K canvas, then POH + reconstruction.

One case = one image in one half; metrics are computed inside that half only.
Images are written to ../pic/<case>/{poh,recon,target}.

Selection: edit CASE / WAVELENGTHS_NM / OUT_ROOT below.
"""
import os
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_fn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import model
from ASM import ASM_Band_limit

# ------------------- parameters -------------------
N, M = 2160, 3840
HALF_H, HALF_W = N // 2, M // 2
LAYOUT_GAP = 16              # gap inside the half
PITCH_VALUES = [3.6e-6, 3.74e-6]
WAVELENGTHS = [660e-9, 532e-9, 473e-9]
EXTRA_SCALES = (4, 2)
WARMUP_ITERATIONS = 3

MODEL_PATH = os.path.join(ROOT, "model_pth_saved", "p_antennanet.pth")
OUT_DIR = os.path.join(ROOT, "pic")

# four selectable cases
CASES = {
    "calligraphy": {
        "path": os.path.join(HERE, "3.png"), "side": "upper",
        "z_focus": 180.0, "z_mm_list": [175.0, 180.0, 185.0],
    },
    "logo": {
        "path": os.path.join(HERE, "4.png"), "side": "lower",
        "z_focus": 230.0, "z_mm_list": [225.0, 230.0, 235.0],
    },
    "cube": {
        "path": os.path.join(HERE, "cube.tif"), "side": "left",
        "z_focus": 150.0, "z_mm_list": [145.0, 150.0, 155.0],
    },
    "soccer": {
        "path": os.path.join(HERE, "soccer.tif"), "side": "right",
        "z_focus": 250.0, "z_mm_list": [245.0, 250.0, 255.0],
    },
}

# ==================== selection ====================
CASE = "calligraphy"          # calligraphy | logo | cube | soccer
WAVELENGTHS_NM = [473, 532, 660]
OUT_ROOT = OUT_DIR

WL_COLOR = {473: "#1f77b4", 532: "#2ca02c", 660: "#d62728"}
PITCH_LINESTYLE = {3.6: "-", 3.74: "--"}


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    if mse < 1.0e-10:
        return 100.0
    return 20.0 * np.log10(1.0 / np.sqrt(mse))


def imread_unicode(path):
    """Read an image, tolerating non-ASCII paths."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError("cannot decode: %s" % path)
    return img


def load_target_intensity(path):
    """Use alpha for RGBA, grayscale otherwise; returns intensity in [0, 1]."""
    img = imread_unicode(path)
    if img.ndim == 3 and img.shape[2] == 4:
        intensity = img[:, :, 3].astype(np.float32) / 255.0
    else:
        gray = (cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
                if img.ndim == 3 else img)
        intensity = gray.astype(np.float32) / 255.0
    return np.clip(intensity, 0.0, 1.0)


def place_in_half(intensity, side):
    """Resize into the given half and zero-pad to the 4K canvas.

    Returns (full canvas, half rect).
    """
    ys, xs = np.where(intensity > 0.02)
    if xs.size:
        content = intensity[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    else:
        content = intensity

    if side in ("upper", "lower"):
        limit_h, limit_w = HALF_H - LAYOUT_GAP, M
    else:
        limit_h, limit_w = N, HALF_W - LAYOUT_GAP

    h, w = content.shape
    scale = min(limit_w / float(w), limit_h / float(h))
    rw = max(1, int(round(w * scale)))
    rh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    patch = cv2.resize(content.astype(np.float32), (rw, rh), interpolation=interp)

    canvas = np.zeros((N, M), dtype=np.float32)
    if side == "upper":
        y0 = (HALF_H - rh) // 2
        x0 = (M - rw) // 2
        canvas[y0:y0 + rh, x0:x0 + rw] = patch
        rect = (0, HALF_H, 0, M)
    elif side == "lower":
        y0 = HALF_H + (HALF_H - rh) // 2
        x0 = (M - rw) // 2
        canvas[y0:y0 + rh, x0:x0 + rw] = patch
        rect = (HALF_H, N, 0, M)
    elif side == "left":
        y0 = (N - rh) // 2
        x0 = (HALF_W - rw) // 2
        canvas[y0:y0 + rh, x0:x0 + rw] = patch
        rect = (0, N, 0, HALF_W)
    else:
        y0 = (N - rh) // 2
        x0 = HALF_W + (HALF_W - rw) // 2
        canvas[y0:y0 + rh, x0:x0 + rw] = patch
        rect = (0, N, HALF_W, M)

    return np.clip(canvas, 0.0, 1.0), rect


def timed_poh(build_inputs, run_network):
    """Return (output, total ms, condition-encoding ms)."""
    if torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        mid = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        net_inputs = build_inputs()
        mid.record()
        output = run_network(*net_inputs)
        end.record()
        torch.cuda.synchronize()
        return output, start.elapsed_time(end), start.elapsed_time(mid)

    t0 = time.perf_counter()
    net_inputs = build_inputs()
    t1 = time.perf_counter()
    output = run_network(*net_inputs)
    t2 = time.perf_counter()
    return output, (t2 - t0) * 1000.0, (t1 - t0) * 1000.0


def main():
    if CASE not in CASES:
        raise SystemExit("unknown CASE=%r; choose from %s" % (CASE, sorted(CASES)))
    case = CASES[CASE]
    wl_list = [float(t) * 1e-9 for t in WAVELENGTHS_NM]

    side = case["side"]
    z_list = list(case["z_mm_list"])
    image_dir = os.path.join(OUT_ROOT, CASE)
    poh_dir = os.path.join(image_dir, "poh")
    recon_dir = os.path.join(image_dir, "recon")
    target_dir = os.path.join(image_dir, "target")
    for _d in (poh_dir, recon_dir, target_dir):
        os.makedirs(_d, exist_ok=True)

    intensity, (ry0, ry1, rx0, rx1) = place_in_half(
        load_target_intensity(case["path"]), side
    )
    cv2.imwrite(os.path.join(target_dir, "target_4k.png"),
                np.uint8(intensity * 255))
    print("case:", CASE, "| side:", side, "| z:", z_list)

    net = model.MainNet(in_channels=1, pitch=PITCH_VALUES[0],
                        extra_scales=EXTRA_SCALES)
    net.load_state_dict(torch.load(MODEL_PATH))
    net.cuda()
    net.eval()

    psnr_path = os.path.join(image_dir, "psnr.txt")
    ssim_path = os.path.join(image_dir, "ssim.txt")
    time_path = os.path.join(image_dir, "poh_time.txt")
    for path, head in ((psnr_path, "PSNR (dB)\n"), (ssim_path, "SSIM\n"),
                       (time_path, "POH time (ms)\n")):
        with open(path, "w") as f:
            f.write(head)

    target_amp = torch.from_numpy(np.sqrt(intensity)).cuda().float().view(1, 1, N, M)

    with torch.no_grad():
        warm = torch.zeros((1, 1, N, M), dtype=torch.float32, device="cuda")
        for _ in range(WARMUP_ITERATIONS):
            timed_poh(lambda: (torch.complex(warm, torch.zeros_like(warm)),),
                      lambda x: net(x, wl_list[0], z_list[0] * 1e-3,
                                    pitch=PITCH_VALUES[0]))
        torch.cuda.synchronize()

    psnr_values, ssim_values = {}, {}
    all_times, cond_times = [], []

    for pitch_value in PITCH_VALUES:
        for wavelength in wl_list:
            wl_nm = int(round(wavelength * 1e9))
            p_curve, s_curve = [], []

            for z_mm in z_list:
                z = z_mm * 1e-3
                with torch.no_grad():
                    holo_phase, poh_ms, cond_ms = timed_poh(
                        lambda: (torch.complex(target_amp,
                                               torch.zeros_like(target_amp)),),
                        lambda x: net(x, wavelength, z, pitch=pitch_value),
                    )
                all_times.append(poh_ms)
                cond_times.append(cond_ms)
                with open(time_path, "a") as f:
                    f.write("pitch=%.2fum, %dnm, %.2fmm: %.2f ms\n"
                            % (pitch_value * 1e6, wl_nm, z_mm, poh_ms))

                stem = "p%.2f_%dnm_%dmm" % (pitch_value * 1e6, wl_nm,
                                            int(round(z_mm)))
                phase_norm = ((holo_phase.squeeze() + torch.pi)
                              % (2.0 * torch.pi)) / (2.0 * torch.pi)
                cv2.imwrite(os.path.join(poh_dir, "phase_%s.png" % stem),
                            np.uint8(phase_norm.cpu().numpy() * 255))

                slm_complex = torch.complex(torch.cos(holo_phase),
                                            torch.sin(holo_phase))
                recon_complex = ASM_Band_limit(
                    uin=slm_complex, z=-z, lamda=wavelength, pitch=pitch_value,
                    bandlimit="limit", cut="cut",
                )
                recon_amp = torch.abs(recon_complex).squeeze().cpu().numpy()
                recon_int = recon_amp * recon_amp
                recon_img = recon_int / max(recon_int.max(), 1e-12)
                cv2.imwrite(os.path.join(recon_dir, "recon_%s.png" % stem),
                            np.uint8(recon_img * 255))

                # metrics inside the half only
                tgt = intensity[ry0:ry1, rx0:rx1]
                rec = recon_amp[ry0:ry1, rx0:rx1]
                p_val = psnr(rec, tgt)
                s_val = ssim_fn(rec, tgt, data_range=1.0)
                p_curve.append(p_val)
                s_curve.append(s_val)
                print("%dnm %.2fum z=%.0fmm  PSNR=%.2f  SSIM=%.4f"
                      % (wl_nm, pitch_value * 1e6, z_mm, p_val, s_val))
                with open(psnr_path, "a") as f:
                    f.write("%dnm, %.2fum, %.2fmm: %.4f\n"
                            % (wl_nm, pitch_value * 1e6, z_mm, p_val))
                with open(ssim_path, "a") as f:
                    f.write("%dnm, %.2fum, %.2fmm: %.4f\n"
                            % (wl_nm, pitch_value * 1e6, z_mm, s_val))

            psnr_values[(pitch_value, wl_nm)] = p_curve
            ssim_values[(pitch_value, wl_nm)] = s_curve

    if all_times:
        mean = sum(all_times) / len(all_times)
        std = (sum((v - mean) ** 2 for v in all_times) / len(all_times)) ** 0.5
        cond = sum(cond_times) / len(cond_times)
        with open(time_path, "a") as f:
            f.write("average total: %.2f ms (std %.2f), condition: %.2f ms\n"
                    % (mean, std, cond))
        print("average POH time: %.2f ms" % mean)

    if len(z_list) > 1:
        for values, ylabel, fname in (
            (psnr_values, "PSNR (dB)", "curve_psnr.png"),
            (ssim_values, "SSIM", "curve_ssim.png"),
        ):
            plt.figure(figsize=(10, 6))
            for (pitch_value, wl_nm), curve in values.items():
                plt.plot(z_list, curve, marker="o",
                         color=WL_COLOR.get(wl_nm, "k"),
                         linestyle=PITCH_LINESTYLE.get(round(pitch_value * 1e6, 2), "-"),
                         label="%.2f um, %d nm" % (pitch_value * 1e6, wl_nm))
            plt.title("%s (%s)" % (CASE, side))
            plt.xlabel("Distance (mm)")
            plt.ylabel(ylabel)
            plt.ylim(bottom=0)
            plt.legend(loc="lower left")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(image_dir, fname), dpi=150)
            plt.close()

    print("done:", image_dir)


if __name__ == "__main__":
    main()
