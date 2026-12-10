"""Evaluate CNH with optional phase conjugation."""

import argparse
import os
import time

# Parse options before loading evaluation dependencies.
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--conj", action=argparse.BooleanOptionalAction, default=True,
    help="Conjugate the saved phase and reconstruct at -z (default).",
)
args = parser.parse_args()

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from holonet import HoloZonePlateNet, InitialDoubleUnet, FinalPhaseOnlyUnet
from utils.pytorch_prototyping.pytorch_prototyping import (
    CHECKPOINT_DEPTHS,
    UNET_BACKEND,
    UNET_FORWARD,
    USE_CHECKPOINTING,
    _checkpoint_active,
)
from propagation_ASM import (
    PROP_BACKEND,
    SIGN_CONVENTION,
    describe_propagation,
    make_zone_plate,
    propagate,
    propagate_reconstruct,
)

HERE = os.path.dirname(os.path.abspath(__file__))


# auto-search the eval image
EVAL_IMAGE_NAME = "0805.png"
EVAL_IMAGE_SUBDIRS = (
    ("DIV2K_train_HR", "d1"),
    ("DIV2K_valid_HR", "d2"),
    ("DIV2K_train_HR",),
    ("DIV2K_valid_HR",),
    (),
)
DIV2K_CANDIDATE_ROOTS = [
    os.environ.get("CNH_DATA_ROOT"),
    r"D:\EXPERIMENTS\Li-XZ\DIV2K",
    r"D:\data\py\CCNN-CGH-main\DIV2K",
    r"D:\EXPERIMENTS\CHEN-JW\pycharm\CCNN\DIV2K",
    os.path.join(HERE, "datasets"),
    os.path.join(HERE, "DIV2K"),
    os.path.join(HERE, "..", "datasets"),
    os.path.join(HERE, "..", "..", "datasets"),
]
# fallback absolute paths
EVAL_IMAGE_FALLBACKS = [
    r"D:\data\py\CCNN-CGH-main\DIV2K\DIV2K_train_HR\0805.png",
    r"D:\EXPERIMENTS\Li-XZ\DIV2K\DIV2K_valid_HR\d2\0805.png",
    r"D:\EXPERIMENTS\Li-XZ\DIV2K\DIV2K_train_HR\d1\0805.png",
    r"D:\EXPERIMENTS\CHEN-JW\pycharm\CCNN\DIV2K\DIV2K_valid_HR\d2\0805.png",
]


def resolve_eval_image():
    env = os.environ.get("CNH_IMG_PATH")
    if env:
        if os.path.isfile(env):
            return os.path.abspath(env)
        raise FileNotFoundError(f"CNH_IMG_PATH does not exist: {env}")

    tried = []
    for raw in list(DIV2K_CANDIDATE_ROOTS) + EVAL_IMAGE_FALLBACKS:
        if not raw:
            continue
        absraw = os.path.abspath(raw)
        if os.path.isfile(absraw):
            return absraw
        if not os.path.isdir(absraw):
            tried.append(f"{absraw} (dir not found)")
            continue
        for sub in EVAL_IMAGE_SUBDIRS:
            cand = os.path.join(absraw, *sub, EVAL_IMAGE_NAME)
            tried.append(cand)
            if os.path.isfile(cand):
                return cand

    raise FileNotFoundError(
        f"cannot find eval image {EVAL_IMAGE_NAME}. Tried:\n  " + "\n  ".join(tried)
        + "\nset CNH_IMG_PATH to the image, or add the data root to DIV2K_CANDIDATE_ROOTS."
    )


imgpath = resolve_eval_image()
pitch_values = [3.6e-6, 3.74e-6]
n, m = 2160, 3840
pad_n = 2304
pad_top = (pad_n - n) // 2
pad_bottom = pad_n - n - pad_top
distance_values = [value * 1e-3 for value in range(180, 231)]
wavelengths = [660e-9, 532e-9, 473e-9]
colors = ["r", "g", "b"]
wavelength_to_channel = {473: 0, 532: 1, 660: 2}
convert = False

PLATE_NORM = "minmax"

    # default weights are the equivalent copy; override with CNH_MODEL_PATH
MODEL_PATH = os.environ.get(
    "CNH_MODEL_PATH",
    os.path.join(HERE, "model_pth_saved", "p_cnh_v3_official.pth"),
)

# Keep conjugate and original results separate.
output_tag = "cnh_based_conj" if args.conj else "cnh_based"
OUT_DIR = os.path.join(HERE, f"out_{output_tag}")
os.makedirs(OUT_DIR, exist_ok=True)
psnr_filename = os.path.join(OUT_DIR, f"psnr_values_{output_tag}.txt")
ssim_filename = os.path.join(OUT_DIR, f"ssim_values_{output_tag}.txt")
time_filename = os.path.join(OUT_DIR, f"time_values_{output_tag}.txt")
SAVE_PHASE = True
SAVE_RECON = args.conj

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    return 100 if mse < 1e-10 else 20 * np.log10(1.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    return ssim(img1, img2, data_range=img1.max() - img1.min())


def loadimage(path, channel=2, flip=0, m=3840, n=2160, convert=False):
    img = cv2.imread(path)
    if img is None:
# clear error on read failure
        raise FileNotFoundError(
            f"cv2.imread failed: {path}\n"
            f"  file exists? {os.path.isfile(path)} (imgpath = {imgpath})"
        )
    img2 = cv2.resize(img, (m, n))
    gray = cv2.split(img2)[channel]

    flip = flip % 4
    if flip == 1:
        gray = cv2.flip(gray, flipCode=1)
    if flip == 2:
        gray = cv2.flip(gray, flipCode=0)
    if flip == 3:
        gray = cv2.flip(gray, flipCode=-1)

    gray = gray / 255.0

    if convert is True:
        gray = srgb_to_lin(gray)

    return torch.from_numpy(gray).to(device).float()


def srgb_to_lin(image):
    thresh = 0.04045
    if torch.is_tensor(image):
        low_val = image <= thresh
        im_out = torch.zeros_like(image)
        im_out[low_val] = 25 / 323 * image[low_val]
        im_out[torch.logical_not(low_val)] = (
            (200 * image[torch.logical_not(low_val)] + 11) / 211
        ) ** (12 / 5)
    else:
        im_out = np.where(image <= thresh,
                          image / 12.92,
                          ((image + 0.055) / 1.055) ** (12 / 5))
    return im_out


WARMUP_ITERATIONS = 3



def timed_poh(build_inputs, run_network):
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


for filename, header in ((psnr_filename, ""), (ssim_filename, ""), (time_filename, "")):
    with open(filename, "w") as file:
        file.write(header)


net = HoloZonePlateNet(
    wavelength=wavelengths[0],
    feature_size=pitch_values[0],
    initial_phase=InitialDoubleUnet(6, 16),
    final_phase_only=FinalPhaseOnlyUnet(8, 32, num_in=2),
    distace_box=[distance_values[0]],
    target_shape=[1, 1, pad_n, m],
).to(device)

_loaded = torch.load(MODEL_PATH, map_location=device, weights_only=False)
if isinstance(_loaded, dict) and "model_state_dict" in _loaded:
    print(f"loaded checkpoint {MODEL_PATH} (epoch={_loaded.get('epoch')}, "
          f"loss entries={len(_loaded.get('loss_list', []))})")
    _loaded = _loaded["model_state_dict"]
net.load_state_dict(_loaded)
net.eval()

n_init = sum(p.numel() for p in net.initial_phase.parameters())
n_final = sum(p.numel() for p in net.final_phase_only.parameters())
print("=" * 62)
print(f"CNH v3 (official Augmented HoloNet, two nets): "
      f"InitialDoubleUnet(6,16) {n_init:,} + "
      f"FinalPhaseOnlyUnet(8,32,2) {n_final:,} = {n_init + n_final:,} params")
print(f"  weights                   : {MODEL_PATH}")
print(f"  phase conjugation         : {args.conj} (-z reconstruction when enabled)")
print(f"  UNET_BACKEND              : {UNET_BACKEND}")
print(f"  UNET_FORWARD              : {UNET_FORWARD} (USE_CHECKPOINTING={USE_CHECKPOINTING})")
print(f"  CHECKPOINT_DEPTHS         : {CHECKPOINT_DEPTHS}")
print(f"  SIGN_CONVENTION           : {SIGN_CONVENTION}")
print(f"  PROP_BACKEND              : {PROP_BACKEND}")
print(f"  checkpoint active         : {_checkpoint_active() and net.training}"
      f" (net.eval() disables it; no effect)")
print("=" * 62)
describe_propagation()
if PROP_BACKEND == "official":
    print("!! PROP_BACKEND='official': PSNR uses the official ASM reconstruction;")
    print("   not directly comparable with the v11/LPLN/CCNN table.")


# condition injection
def apply_condition(network, z_value, wavelength, pitch_value):
    network.wavelength = wavelength
    network.feature_size = [pitch_value, pitch_value]
    network.distance_box = [z_value]
    network.linear_conv = True


def forward_holo(network, input_amp, plate, z_value, wavelength, pitch_value):
    apply_condition(network, z_value, wavelength, pitch_value)
    return network(input_amp, plate, 0, None)


with torch.no_grad():
    _warm_input = F.pad(
        torch.zeros((1, 1, n, m), dtype=torch.float32, device=device),
        (0, 0, pad_top, pad_bottom), mode="constant", value=0,
    )
    _warm_plate = make_zone_plate(distance_values[0], wavelengths[0], pitch_values[0], pad_n, m)
    if PLATE_NORM == "minmax":
        _warm_plate = (_warm_plate - _warm_plate.min()) / (
            _warm_plate.max() - _warm_plate.min() + 1e-8
        )
    else:
        _warm_plate = ((_warm_plate + torch.pi) % (2 * torch.pi)) / (2 * torch.pi)
    for _ in range(WARMUP_ITERATIONS):
        timed_poh(
            lambda: (_warm_input, _warm_plate, distance_values[0], wavelengths[0], pitch_values[0]),
            lambda inp, plate, zz, ww, pp: forward_holo(net, inp, plate, zz, ww, pp),
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)

psnr_values = []
ssim_values = []
all_poh_times = []
all_cond_times = []

for pitch_value in pitch_values:
    pitch_um = pitch_value * 1e6
    for wavelength in wavelengths:
        wl_nm = int(round(wavelength * 1e9))
        channel = wavelength_to_channel[wl_nm]

        input_gray = loadimage(imgpath, channel=channel, flip=0, m=m, n=n, convert=convert)
        target_amp = input_gray.sqrt().view(1, 1, n, m)
        psnr_wavelength = []
        ssim_wavelength = []

        for z in tqdm(distance_values, desc=f"CNH v3 US {pitch_um:.2f}um {wl_nm}nm"):
            with torch.no_grad():
                def _build_inputs():
                    input_amp = F.pad(target_amp, (0, 0, pad_top, pad_bottom),
                                      mode="constant", value=0)
                    plate = make_zone_plate(z, wavelength, pitch_value, pad_n, m)
                    if PLATE_NORM == "minmax":
                        plate = (plate - plate.min()) / (plate.max() - plate.min() + 1e-8)
                    else:
                        plate = ((plate + torch.pi) % (2 * torch.pi)) / (2 * torch.pi)
                    return input_amp, plate, z, wavelength, pitch_value

                holo_phase_pad, poh_time_ms, cond_time_ms = timed_poh(
                    _build_inputs,
                    lambda inp, plate, zz, ww, pp: forward_holo(net, inp, plate, zz, ww, pp),
                )
                all_poh_times.append(poh_time_ms)
                all_cond_times.append(cond_time_ms)

                with open(time_filename, "a") as time_file:
                    time_file.write(f"pitch={pitch_um:.2f}um, {wl_nm}nm, "
                                    f"{z * 1000:.2f}mm: {poh_time_ms:.2f} ms\n")

                holo_phase = holo_phase_pad[:, :, pad_top:pad_n - pad_bottom, :]
                if args.conj:
                    holo_phase = -holo_phase

                if SAVE_PHASE:
                    phase_norm = ((holo_phase.squeeze() + torch.pi) % (2 * torch.pi)) / (2 * torch.pi)
                    cv2.imwrite(
                        os.path.join(OUT_DIR,
                                     f"phase_{output_tag}_p{pitch_um:.2f}_{wl_nm}nm_{int(z * 1000)}mm.png"),
                        np.uint8(phase_norm.cpu().numpy() * 255),
                    )

                slm_complex = torch.complex(torch.cos(holo_phase), torch.sin(holo_phase))
                if args.conj:
                    recon_complex = propagate(slm_complex, -z, wavelength, pitch_value)
                else:
                    recon_complex = propagate_reconstruct(slm_complex, z, wavelength, pitch_value)
                recon_np = torch.abs(recon_complex).squeeze().cpu().numpy()

                if SAVE_RECON:
                    recon_img = recon_np ** 2
                    recon_img /= max(recon_img.max(), 1e-12)
                    cv2.imwrite(
                        os.path.join(OUT_DIR,
                                     f"recon_cnh_based_p{pitch_um:.2f}_{wl_nm}nm_{int(z * 1000)}mm.png"),
                        np.uint8(recon_img * 255),
                    )

                target_np = target_amp.squeeze().cpu().numpy()
                psnr_value = psnr(recon_np, target_np)
                ssim_value = compute_ssim(recon_np, target_np)
                psnr_wavelength.append(psnr_value)
                ssim_wavelength.append(ssim_value)

                print(f"pitch: {pitch_um:.2f}um, wavelength: {wl_nm}nm, z: {z * 1000:.1f}mm, "
                      f"psnr: {psnr_value:.4f}, ssim: {ssim_value:.4f}, time: {poh_time_ms:.2f} ms")

                with open(psnr_filename, "a") as psnr_file:
                    psnr_file.write(f"pitch={pitch_um:.2f}um, {wl_nm}nm, "
                                    f"{z * 1000:.2f}mm: PSNR = {psnr_value:.4f} dB\n")
                with open(ssim_filename, "a") as ssim_file:
                    ssim_file.write(f"pitch={pitch_um:.2f}um, {wl_nm}nm, "
                                    f"{z * 1000:.2f}mm: SSIM = {ssim_value:.4f}\n")

        psnr_values.append(psnr_wavelength)
        ssim_values.append(ssim_wavelength)

if all_poh_times:
    total_mean = sum(all_poh_times) / len(all_poh_times)
    total_std = (sum((v - total_mean) ** 2 for v in all_poh_times) / len(all_poh_times)) ** 0.5
    cond_mean = sum(all_cond_times) / len(all_cond_times) if all_cond_times else 0.0
    with open(time_filename, "a") as time_file:
        time_file.write("-" * 60 + "\n")
        time_file.write("Scope: condition encoding + input assembly + network forward\n")
        time_file.write(f"Average total POH time: {total_mean:.2f} ms (std {total_std:.2f} ms)\n")
        time_file.write(f"Average condition-encoding part: {cond_mean:.2f} ms\n")
        time_file.write(f"Average network forward part: {total_mean - cond_mean:.2f} ms\n")
    print(f"\nAverage total POH time: {total_mean:.2f} ms "
          f"(condition encoding {cond_mean:.2f} ms, network {total_mean - cond_mean:.2f} ms)")

z_values = np.array(distance_values) * 1000
for name, values, ylabel in (("psnr", psnr_values, "PSNR (dB)"), ("ssim", ssim_values, "SSIM")):
    plt.figure(figsize=(10, 6))
    for i, (pitch_value, wavelength) in enumerate(
        (p, w) for p in pitch_values for w in wavelengths
    ):
        plt.plot(z_values, values[i], marker="o", color=colors[i % len(colors)],
                 label=f"{pitch_value * 1e6:.2f} um, {int(round(wavelength * 1e9))} nm")
    plt.title("CNH v3 (official Augmented HoloNet, two-net, upstream-style)")
    plt.xlabel("Distance (mm)")
    plt.ylabel(ylabel)
    if name == "psnr":
        plt.ylim(10, 30)
        plt.yticks(np.arange(0, 31, 5))
    else:
        plt.ylim(0, 1)
    plt.legend(loc="lower left", fontsize=17, markerscale=1.2)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"cnh_based_{name}.png"))
    plt.close()

print(f"results written to {OUT_DIR}/")
