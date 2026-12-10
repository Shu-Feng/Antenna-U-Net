"""Evaluate native Ryu NetB over a depth sweep at fixed wavelength and pitch."""

import argparse
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity
import torch
from tqdm import tqdm

from config import (DATA_DIR, DEFAULT_PROPAGATION, DEPTHS_MM, EVAL_DIR, GRID,
                    MODEL_PATH, PITCH, WAVELENGTH)
from model import RyuNetB
from propagation import propagate_reconstruct
from tools import load_amplitude, resolve_device, save_image, save_phase


def metrics(reconstruction, target):
    mse = np.mean((reconstruction - target) ** 2)
    psnr = 100 if mse < 1e-10 else -10 * np.log10(mse)
    ssim = structural_similarity(
        reconstruction, target, data_range=reconstruction.max() - reconstruction.min()
    )
    return psnr, ssim


def plot_metrics(depths, psnr_values, ssim_values, path):
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for ax, values, label in zip(axes, (psnr_values, ssim_values), ("PSNR (dB)", "SSIM")):
        ax.plot(depths, values, marker="o", markersize=3)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].set_title("Native Ryu NetB (532 nm, 3.60 um)")
    axes[1].set_xlabel("Distance (mm)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path,
                        default=os.environ.get("RYU_NETB_IMG_PATH") or DATA_DIR / "0805.jpg")
    parser.add_argument("--checkpoint", type=Path,
                        default=os.environ.get("RYU_NETB_MODEL_PATH") or MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--distance-mm", nargs="+", type=int, default=DEPTHS_MM,
                        help="Distances to evaluate (default: 180 to 230 mm).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if any(depth <= 0 for depth in args.distance_mm):
        parser.error("--distance-mm values must be positive.")
    for path, label in ((args.image, "Image"), (args.checkpoint, "NetB checkpoint")):
        if not path.expanduser().is_file():
            parser.error(f"{label} not found: {path}")
    try:
        device = resolve_device(args.device)
    except ValueError as error:
        parser.error(str(error))

    checkpoint = torch.load(args.checkpoint.expanduser(), map_location="cpu", weights_only=True)
    backend = DEFAULT_PROPAGATION
    if "model_state_dict" in checkpoint:
        backend = checkpoint.get("config", {}).get("propagation", backend)
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
    net = RyuNetB(backend)
    net.load_state_dict(state, strict=True)
    del state, checkpoint
    net.to(device).eval()
    print(net.describe())

    output_dir = args.output_dir.expanduser()
    phase_dir = output_dir / "phase_maps"
    recon_dir = output_dir / "recon_maps"
    phase_dir.mkdir(parents=True, exist_ok=True)
    recon_dir.mkdir(parents=True, exist_ok=True)
    amplitude = load_amplitude(args.image.expanduser(), GRID, device)
    target = amplitude[0, 0].cpu().numpy()
    save_image(output_dir / "target_532nm.png", target ** 2)
    psnr_values, ssim_values = [], []

    with torch.inference_mode(), (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("distance_mm", "psnr_db", "ssim"))
        for depth_mm in tqdm(args.distance_mm, desc="Native Ryu NetB"):
            depth = depth_mm / 1000
            phase = net(amplitude, z=depth)
            field = torch.polar(torch.ones_like(phase), phase)
            reconstruction = propagate_reconstruct(
                field, z=depth, wavelength=WAVELENGTH, pitch=PITCH, backend=backend
            ).abs()[0, 0].cpu().numpy()

            psnr, ssim = metrics(reconstruction, target)
            psnr_values.append(psnr)
            ssim_values.append(ssim)
            writer.writerow((depth_mm, f"{psnr:.6f}", f"{ssim:.6f}"))

            save_phase(phase_dir / f"phase_{depth_mm}mm.png", phase)
            intensity = reconstruction ** 2
            save_image(recon_dir / f"recon_{depth_mm}mm.png", intensity / max(intensity.max(), 1e-12))

    plot_metrics(args.distance_mm, psnr_values, ssim_values, output_dir / "metrics.png")
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    main()
