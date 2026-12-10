"""Evaluate a trained Net-B checkpoint over depth, wavelength and pitch."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

import model
import tools
from config import (EVAL_DISTANCES, GRID, NET_KWARGS, OUTPUT_TAG, PITCH_VALUES,
                    WAVELENGTH_TO_CHANNEL, WAVELENGTHS)
from propagation import backend_description, propagate_reconstruct

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       f"out_{OUTPUT_TAG}")

WEIGHTS_PATH = os.path.join(OUT_DIR, f"p_{OUTPUT_TAG}.pth")
RECON_BACKEND = "asm"

TRAIN_RANGE = (180, 230)
imgpath = r"D:\EXPERIMENTS\Li-XZ\DIV2K\DIV2K_valid_HR\d2\0805.png"

pitch_values = PITCH_VALUES
wavelengths = WAVELENGTHS

n, m = GRID
convert = False
distance_values = EVAL_DISTANCES

os.makedirs(OUT_DIR, exist_ok=True)

psnr_filename = os.path.join(OUT_DIR, f"psnr_values_{OUTPUT_TAG}.txt")
ssim_filename = os.path.join(OUT_DIR, f"ssim_values_{OUTPUT_TAG}.txt")
psnr_png = os.path.join(OUT_DIR, f"psnr_curve_{OUTPUT_TAG}.png")
ssim_png = os.path.join(OUT_DIR, f"ssim_curve_{OUTPUT_TAG}.png")


def psnr(img1, img2):
    mse = np.mean((img1 - img2) ** 2)
    if mse < 1.0e-10:
        return 100
    return 20 * np.log10(1.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    return ssim(img1, img2, data_range=img1.max() - img1.min())


net = model.RyuHoloNet(**NET_KWARGS)
if not os.path.isfile(WEIGHTS_PATH):
    raise FileNotFoundError(f"no checkpoint at {WEIGHTS_PATH}; run train.py")
model.load_weights(net, WEIGHTS_PATH)
net.cuda()
net.eval()

print(net.describe())
print(f"reconstruction operator: {backend_description(RECON_BACKEND)}")

for path in (psnr_filename, ssim_filename):
    open(path, "w").close()

psnr_values = []
ssim_values = []
phase_dir = os.path.join(OUT_DIR, "phase_maps")
recon_dir = os.path.join(OUT_DIR, "recon_maps")
os.makedirs(phase_dir, exist_ok=True)
os.makedirs(recon_dir, exist_ok=True)

for pitch_value in pitch_values:
    for wavelength in wavelengths:
        wl_nm = int(round(wavelength * 1e9))
        channel = WAVELENGTH_TO_CHANNEL[wl_nm]

        input_image = tools.Loadimage(
            path=imgpath, channel=channel, flip=0, m=m, n=n, convert=convert)
        target_amp = torch.sqrt(
            torch.clamp(torch.from_numpy(input_image).cuda().float(), min=0.0)
        ).view(1, 1, n, m)

        psnr_curve = []
        ssim_curve = []

        for z in tqdm(distance_values,
                      desc=f"pitch={pitch_value * 1e6:.2f}um {wl_nm}nm"):
            with torch.no_grad():
                holo_phase = net(
                    torch.complex(target_amp, torch.zeros_like(target_amp)),
                    z=z, wavelength=wavelength, pitch=pitch_value)

            phase_norm = ((holo_phase.squeeze() + torch.pi) % (2.0 * torch.pi)) / (
                2.0 * torch.pi)
            cv2.imwrite(
                os.path.join(phase_dir,
                             f"phase_{OUTPUT_TAG}_p{pitch_value * 1e6:.2f}_"
                             f"{wl_nm}nm_{int(z * 1000)}mm.png"),
                np.uint8(phase_norm.cpu().numpy() * 255))

            slm_complex = torch.complex(torch.cos(holo_phase),
                                        torch.sin(holo_phase))
            recon_complex = propagate_reconstruct(
                slm_complex, z=z, wavelength=wavelength, pitch=pitch_value,
                backend=RECON_BACKEND)
            recon_amp = torch.abs(recon_complex).squeeze().cpu().numpy()
            recon_intensity = recon_amp * recon_amp
            recon_image = recon_intensity / max(recon_intensity.max(), 1e-12)
            cv2.imwrite(
                os.path.join(recon_dir,
                             f"recon_{OUTPUT_TAG}_p{pitch_value * 1e6:.2f}_"
                             f"{wl_nm}nm_{int(z * 1000)}mm.png"),
                np.uint8(recon_image * 255))

            target_amp_np = target_amp.cpu().numpy().squeeze()
            psnr_value = psnr(recon_amp, target_amp_np)
            ssim_value = compute_ssim(recon_amp, target_amp_np)
            psnr_curve.append(psnr_value)
            ssim_curve.append(ssim_value)

            in_train = TRAIN_RANGE[0] <= z * 1000 <= TRAIN_RANGE[1]
            print(f"wavelength: {wl_nm}nm, z: {z * 1000:.1f}mm "
                  f"[{'train' if in_train else 'EXTRAPOLATE'}], "
                  f"psnr: {psnr_value:.4f}, ssim: {ssim_value:.4f}")

            with open(psnr_filename, "a") as file:
                file.write(f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                           f"{z * 1000:.2f}mm: PSNR = {psnr_value:.4f} dB\n")
            with open(ssim_filename, "a") as file:
                file.write(f"pitch={pitch_value * 1e6:.2f}um, {wl_nm}nm, "
                           f"{z * 1000:.2f}mm: SSIM = {ssim_value:.4f}\n")

        psnr_values.append(psnr_curve)
        ssim_values.append(ssim_curve)


z_values = np.array(distance_values) * 1000
labels = [f"{pitch * 1e6:.2f} um, {int(round(wl * 1e9))} nm"
          for pitch in pitch_values for wl in wavelengths]


def plot_curves(values, ylabel, title, ylim, out_path):
    plt.figure(figsize=(10, 6))
    for curve, label in zip(values, labels):
        curve = np.array(curve)
        train_mask = (z_values >= TRAIN_RANGE[0]) & (z_values <= TRAIN_RANGE[1])
        plt.plot(z_values[train_mask], curve[train_mask], marker="o",
                 label=label, linewidth=1.6)
        for mask in (z_values < TRAIN_RANGE[0], z_values > TRAIN_RANGE[1]):
            if mask.any():
                plt.plot(z_values[mask], curve[mask], marker="o",
                         linestyle="--", linewidth=1.2, alpha=0.7)
    plt.axvspan(TRAIN_RANGE[0], TRAIN_RANGE[1], color="gray", alpha=0.08)
    plt.title(title)
    plt.ylim(*ylim)
    plt.xlabel("Distance (mm)")
    plt.ylabel(ylabel)
    plt.legend(loc="lower left", fontsize=11)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    print(f"saved {out_path}")


plot_curves(psnr_values, "PSNR (dB)",
            "Net-B cascade, solid = trained range 180-230 mm",
            (10, 30), psnr_png)
plot_curves(ssim_values, "SSIM",
            "Net-B cascade, solid = trained range 180-230 mm",
            (0, 1), ssim_png)

print(f"\nResults written to {OUT_DIR}")
