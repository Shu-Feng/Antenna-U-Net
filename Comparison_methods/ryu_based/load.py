"""
Depth-conditioned single-U-Net baseline: evaluation script.
"""

import os

import cv2
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

import model as ryu_model
import tools
from ASM import ASM_Band_limit
from propagation import backend_description, propagate_reconstruct


# =====================================================================
# =====================================================================

OUTPUT_TAG = "ryu_based"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       f"out_{OUTPUT_TAG}")

NET_KWARGS = dict(
    in_channels=1,
    nf0=8,
    num_down=4,
    max_channels=128,
    fuse_mode="sum",
)

RECON_BACKEND = "asm"

# ---------------------------------------------------------------------
#            （out_ryu_based/p_ryu_based.pth）
#
#
# ---------------------------------------------------------------------
USE_LATEST_CKPT = False

if USE_LATEST_CKPT:
    WEIGHTS_PATH = os.path.join(OUT_DIR, "checkpoints", "latest.pth")
else:
    WEIGHTS_PATH = os.path.join(OUT_DIR, "p_ryu_based.pth")

# 231-260）
TRAIN_RANGE = (180, 230)
# imgpath = (
#     r"D:\EXPERIMENTS\CHEN-JW\pycharm\CCNN\DIV2K"
#     r"\DIV2K_valid_HR\d2\0805.png"
# )
imgpath = (
    r"D:\data\py\CCNN-CGH-main\DIV2K"
    r"\DIV2K_train_HR\0805.png"
)

n, m = 2160, 3840
convert = False

WARMUP_ITERATIONS = 3


def psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse < 1.0e-10:
        return 100
    return 20 * np.log10(1.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    return ssim(img1, img2, data_range=img1.max() - img1.min())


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
        return (output,
                start_event.elapsed_time(end_event),
                start_event.elapsed_time(mid_event))

    start = time.perf_counter()
    net_inputs = build_inputs()
    mid = time.perf_counter()
    output = run_network(*net_inputs)
    end = time.perf_counter()
    return output, (end - start) * 1000.0, (mid - start) * 1000.0


# =====================================================================
# =====================================================================

net = ryu_model.RyuHoloNet(**NET_KWARGS)

if not os.path.isfile(WEIGHTS_PATH):
    raise FileNotFoundError(
        f"weights not found: {WEIGHTS_PATH}\n"
        + ("(USE_LATEST_CKPT=True requires at least 1 finished epoch;"
           "checkpoint exists only then.)\n" if USE_LATEST_CKPT else "")
        + "run train.py first."
    )

_meta = torch.load(WEIGHTS_PATH, map_location="cpu")
if isinstance(_meta, dict) and "model_state_dict" in _meta:
    _epoch_in_ckpt = _meta.get("epoch", None)
    if _epoch_in_ckpt is not None:
        print(f"loaded checkpoint: finished epoch {int(_epoch_in_ckpt) + 1}")
del _meta

# nested keys are accepted,
ryu_model.load_weights_auto(net, WEIGHTS_PATH)
net.cuda()
net.eval()

print(f"weights: {WEIGHTS_PATH}")

print(net.describe())
print(f"reconstruction: {backend_description(RECON_BACKEND)}")


# =============================================================================
# Four images @ pitch 3.6 um, z = 180-230 mm (1 mm step), three wavelengths.
# Outputs: pic/<image>/{poh,recon} + psnr_ssim txt. Nothing else.
# =============================================================================

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PIC_ROOT = os.path.join(ROOT, "pic")
DATA_DIR = os.path.join(ROOT, "data")

IMAGES = {
    "805": os.path.join(DATA_DIR, "0805.jpg"),
    "815": os.path.join(DATA_DIR, "0815.jpg"),
    "图像1": os.path.join(DATA_DIR, "1.png"),
    "图像10": os.path.join(DATA_DIR, "2.png"),
}
WAVELENGTHS = [473e-9, 532e-9, 660e-9]
CHANNELS = {473: 0, 532: 1, 660: 2}
PITCH = 3.6e-6
# evaluation grid: same 180-230 mm / 1 mm protocol as AntennaNet/load.py
DISTANCE_VALUES_MM = tuple(range(TRAIN_RANGE[0], TRAIN_RANGE[1] + 1))
DISTANCE_LABEL = f"{DISTANCE_VALUES_MM[0]}-{DISTANCE_VALUES_MM[-1]}mm"

with torch.no_grad():
    warm_amp = torch.zeros((1, 1, n, m), dtype=torch.float32, device="cuda")
    for _ in range(WARMUP_ITERATIONS):
        net(torch.complex(warm_amp, torch.zeros_like(warm_amp)),
            wavelength=WAVELENGTHS[0], z=DISTANCE_VALUES_MM[0] * 1e-3,
            pitch=PITCH)
    torch.cuda.synchronize()

for image_name, image_path in IMAGES.items():
    image_dir = os.path.join(PIC_ROOT, image_name)
    poh_dir = os.path.join(image_dir, "poh")
    recon_dir = os.path.join(image_dir, "recon")
    os.makedirs(poh_dir, exist_ok=True)
    os.makedirs(recon_dir, exist_ok=True)
    metric_path = os.path.join(
        image_dir, f"psnr_ssim_3.60um_{DISTANCE_LABEL}.txt")

    with open(metric_path, "w") as f:
        f.write("image=%s, model=ryu_based, pitch=3.60um, z=%s\n"
                % (image_name, DISTANCE_LABEL))

    for wavelength in WAVELENGTHS:
        wl_nm = int(round(wavelength * 1e9))
        channel = CHANNELS[wl_nm]

        input_image = tools.Loadimage(
            path=image_path, channel=channel, flip=0, m=m, n=n, convert=convert)
        target_amp = torch.sqrt(
            torch.clamp(torch.from_numpy(input_image).cuda().float(), min=0.0)
        ).view(1, 1, n, m)
        target_amp_np = target_amp.cpu().numpy().squeeze()

        psnr_values = []
        ssim_values = []
        poh_times = []

        for z_mm in tqdm(DISTANCE_VALUES_MM,
                         desc=f"{wl_nm}nm"):
            with torch.no_grad():
                holo_phase, poh_ms, _ = timed_poh(
                    lambda: (torch.complex(target_amp,
                                           torch.zeros_like(target_amp)),),
                    lambda x: net(x, wavelength=wavelength, z=z_mm * 1e-3,
                                  pitch=PITCH),
                )
            poh_times.append(poh_ms)

            phase_norm = (
                (holo_phase.squeeze() + torch.pi) % (2.0 * torch.pi)
            ) / (2.0 * torch.pi)
            cv2.imwrite(
                os.path.join(poh_dir,
                             f"phase_p3.60_{wl_nm}nm_{z_mm}mm.png"),
                np.uint8(phase_norm.cpu().numpy() * 255),
            )

            slm_complex = torch.complex(torch.cos(holo_phase),
                                        torch.sin(holo_phase))
            recon_complex = ASM_Band_limit(
                uin=slm_complex, z=-z_mm * 1e-3, lamda=wavelength, pitch=PITCH,
                bandlimit="limit", cut="cut",
            )
            recon_amp = torch.abs(recon_complex).squeeze().cpu().numpy()
            recon_intensity = recon_amp * recon_amp
            recon_image = recon_intensity / max(recon_intensity.max(), 1e-12)
            cv2.imwrite(
                os.path.join(recon_dir,
                             f"recon_p3.60_{wl_nm}nm_{z_mm}mm.png"),
                np.uint8(recon_image * 255),
            )

            p_val = psnr(recon_amp, target_amp_np)
            s_val = compute_ssim(recon_amp, target_amp_np)
            psnr_values.append(p_val)
            ssim_values.append(s_val)
            print(f"{image_name} {wl_nm}nm z={z_mm}mm: PSNR={p_val:.4f} "
                  f"SSIM={s_val:.4f} ({poh_ms:.1f} ms)")
            with open(metric_path, "a") as f:
                f.write(f"pitch=3.60um, {wl_nm}nm, {z_mm:.2f}mm: "
                        f"PSNR = {p_val:.4f} dB, SSIM = {s_val:.4f}\n")

        mean_psnr = sum(psnr_values) / len(psnr_values)
        mean_ssim = sum(ssim_values) / len(ssim_values)
        mean_poh = sum(poh_times) / len(poh_times)
        print(f"{image_name} {wl_nm}nm: mean over {DISTANCE_LABEL} "
              f"PSNR={mean_psnr:.4f} SSIM={mean_ssim:.4f} "
              f"({mean_poh:.1f} ms)")
        with open(metric_path, "a") as f:
            f.write(f"mean over {DISTANCE_LABEL}: "
                    f"PSNR = {mean_psnr:.4f} dB, SSIM = {mean_ssim:.4f}, "
                    f"POH = {mean_poh:.2f} ms\n")

print("done ->", PIC_ROOT)
