"""Evaluate the native one-step DPM baseline."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch
from tqdm import tqdm

from dpm import dpm
from propagation import ASMPropagator
from tools import (
    compute_ssim,
    load_target_amplitude,
    psnr,
    save_phase_image,
    save_recon_image,
    write_metric_line,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Optical setup and image preprocessing
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1] / "data"
WAVELENGTH_TO_CHANNEL = {660: 2, 532: 1, 473: 0}
BANDLIMIT = False
CONVERT = False
TARGET_PHASE = None


def save_curve(output_dir, distances, curves, metric, ylabel, limits):
    fig, ax = plt.subplots(figsize=(10, 6))
    for wavelength_nm, values in curves.items():
        ax.plot(distances, values, marker="o", label=f"{wavelength_nm} nm")
    ax.set(xlabel="Distance (mm)", ylabel=ylabel, ylim=limits, title=f"DPM - {metric.upper()}")
    ax.grid(True)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output_dir / f"{metric}_curve_dpm.png", dpi=200)
    plt.close(fig)


@torch.no_grad()
def evaluate(args, device):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    curves = {}
    with (
        (args.output_dir / "psnr_values_dpm.txt").open("w", encoding="utf-8") as psnr_log,
        (args.output_dir / "ssim_values_dpm.txt").open("w", encoding="utf-8") as ssim_log,
        (args.output_dir / "time_values_dpm.txt").open("w", encoding="utf-8") as time_log,
    ):
        time_log.write("Generation Time (ms): target-to-SLM propagation and encoding only.\n")
        for wavelength_nm in args.wavelengths:
            wavelength = wavelength_nm * 1e-9
            amp = load_target_amplitude(
                args.image, WAVELENGTH_TO_CHANNEL[wavelength_nm],
                args.width, args.height, CONVERT, device,
            )
            target = amp.squeeze().cpu().numpy()
            phase = None if TARGET_PHASE is None else torch.full_like(amp, TARGET_PHASE)
            scores = curves[wavelength_nm] = {"psnr": [], "ssim": []}
            for z_mm in tqdm(args.distances_mm, desc=f"{wavelength_nm} nm"):
                z = z_mm * 1e-3
                prop_kwargs = dict(
                    wavelength=wavelength, pitch=args.pitch, height=args.height,
                    width=args.width, device=device, bandlimit=BANDLIMIT,
                )
                backward = ASMPropagator(z=z, **prop_kwargs)
                slm_phase, elapsed_ms = dpm(amp, phase, backward)
                del backward

                forward = ASMPropagator(z=-z, **prop_kwargs)
                slm_field = torch.complex(torch.cos(slm_phase), torch.sin(slm_phase))
                recon_amp = forward(slm_field).abs()
                del forward
                recon = recon_amp.squeeze().cpu().numpy()

                # Least-squares brightness fit for amplitude-domain metrics only.
                scale = float((recon * target).sum()) / max(float((recon * recon).sum()), 1e-12)
                psnr_value = psnr(scale * recon, target)
                ssim_value = compute_ssim(scale * recon, target)
                scores["psnr"].append(psnr_value)
                scores["ssim"].append(ssim_value)

                tag = f"dpm_p{args.pitch * 1e6:.2f}_{wavelength_nm}nm_{z_mm:g}mm"
                save_phase_image(slm_phase, args.output_dir / f"phase_{tag}.png")
                save_recon_image(recon_amp, args.output_dir / f"recon_{tag}.png")
                write_metric_line(psnr_log, args.pitch, wavelength_nm, z_mm, psnr_value, "PSNR")
                write_metric_line(ssim_log, args.pitch, wavelength_nm, z_mm, ssim_value, "SSIM")
                time_log.write(f"{tag}: {elapsed_ms:.2f} ms\n")
                print(f"{tag}: PSNR={psnr_value:.4f} dB, SSIM={ssim_value:.4f}, {elapsed_ms:.2f} ms")

    if not args.no_plots:
        for metric, ylabel, limits in (("psnr", "PSNR (dB)", (0, 35)), ("ssim", "SSIM", (0, 1))):
            values = {nm: scores[metric] for nm, scores in curves.items()}
            save_curve(args.output_dir, args.distances_mm, values, metric, ylabel, limits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DATA_DIR / "0805.jpg")
    parser.add_argument("--output-dir", type=Path, default=HERE / "pic" / "eval")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--width", type=int, default=3840)
    parser.add_argument("--height", type=int, default=2160)
    parser.add_argument("--pitch", type=float, default=3.6e-6, help="Pixel pitch in meters.")
    parser.add_argument("--distances-mm", type=float, nargs="+", default=[205.0])
    parser.add_argument("--wavelengths", type=int, nargs="+", choices=WAVELENGTH_TO_CHANNEL,
                        default=sorted(WAVELENGTH_TO_CHANNEL))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if min(args.width, args.height) < 7:
        parser.error("Width and height must be at least 7 pixels for SSIM.")
    if not np.isfinite(args.pitch) or args.pitch <= 0 or not np.isfinite(args.distances_mm).all():
        parser.error("Pitch must be positive and all distances must be finite.")
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this PyTorch installation.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    evaluate(args, device)


if __name__ == "__main__":
    main()
