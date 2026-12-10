"""Evaluate the SFO wavelength models over a distance sweep."""

import argparse
import csv
import os
from pathlib import Path
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import torch
from scipy import io
from skimage.metrics import structural_similarity
from tqdm import tqdm

from config import (
    CENTER_DISTANCE_MM, DATA_DIR, DIMENSION_TAG, DISTANCE_VALUES_MM, HEIGHT, HERE,
    KERNEL_DIM, N_EMBED, PITCH_MM, WAVELENGTH_ORDER_NM,
    WAVELENGTH_TO_CHANNEL, WIDTH, stage_paths,
)
from loss import ReconstructionLoss
from model.FourierNet import Flex_FourierNet
from propagation import ReconstructionASM
from tools import Loadimage


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate SFO checkpoints over a distance sweep."
    )
    parser.add_argument(
        "--wavelength",
        type=int,
        choices=WAVELENGTH_ORDER_NM,
        nargs="+",
        default=WAVELENGTH_ORDER_NM,
        help="One or more wavelength models (default: all three).",
    )
    parser.add_argument("--image", type=Path, default=DATA_DIR / "1.png")
    parser.add_argument("--distance-start", type=int, default=DISTANCE_VALUES_MM[0])
    parser.add_argument("--distance-end", type=int, default=DISTANCE_VALUES_MM[-1])
    parser.add_argument("--distance-step", type=int, default=1)
    parser.add_argument(
        "--weights", choices=("best", "latest", "final"), default="best",
        help="Checkpoint source. best/latest fall back to the final model.",
    )
    parser.add_argument("--checkpoint", type=Path,
                        help="Use an existing checkpoint with a single selected wavelength.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-save-images", action="store_true")
    args = parser.parse_args(argv)
    args.image = args.image.expanduser().resolve()
    args.wavelength = tuple(dict.fromkeys(args.wavelength))
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if args.checkpoint and len(args.wavelength) != 1:
        parser.error("--checkpoint requires exactly one --wavelength.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this PyTorch installation.")
    if args.distance_step < 1 or args.distance_start > args.distance_end:
        parser.error("distance range must be ascending with a positive step")
    args.distances = range(
        args.distance_start, args.distance_end + 1, args.distance_step
    )
    return args


def resolve_checkpoint(args, wavelength):
    if args.checkpoint:
        path = args.checkpoint.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    cfg = stage_paths(wavelength)
    candidates = {
        "best": (cfg["best_checkpoint_path"], cfg["model_path"]),
        "latest": (cfg["resume_checkpoint_path"], cfg["model_path"]),
        "final": (cfg["model_path"],),
    }[args.weights]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No {args.weights} weights found for {wavelength} nm. Checked:\n"
        + "\n".join(str(path) for path in candidates)
        + "\nRun train.py or use --checkpoint with the matching wavelength."
    )


def load_model(wavelength, checkpoint_path, device):
    model = Flex_FourierNet(
        wl=float(wavelength),
        center_distance=CENTER_DISTANCE_MM,
        pitch=PITCH_MM,
        n_embed=N_EMBED,
        kernel_dim=KERNEL_DIM,
        resolution=(HEIGHT, WIDTH),
    ).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        saved_wavelength = state.get("config", {}).get("WAVELENGTH_NM")
        if saved_wavelength is not None and float(saved_wavelength) != wavelength:
            raise ValueError(f"Checkpoint is for {saved_wavelength} nm, not {wavelength} nm.")
        state = state["model_state_dict"]
    model.load_state_dict(state)
    return model.eval()


def load_target(path, wavelength, device):
    """Turn one BGR channel into an amplitude target."""
    gray = Loadimage(path, channel=WAVELENGTH_TO_CHANNEL[wavelength],
                     m=WIDTH, n=HEIGHT, convert=False)
    gray = torch.from_numpy(gray)
    gray = torch.sqrt(gray).view(1, 1, HEIGHT, WIDTH).float()
    return gray.to(device=device, dtype=torch.float32)


def psnr(image, target):
    mse = float(np.mean((image - target) ** 2))
    return 100.0 if mse <= 1.0e-12 else 10.0 * np.log10(1.0 / mse)


def save_images(output_dir, image_tag, wavelength, distance, phase, recon, target):
    stem = f"{image_tag}_{wavelength}nm_{distance}mm"
    phase_np = ((phase.squeeze().cpu().numpy() + np.pi) % (2 * np.pi)) / (2 * np.pi)
    recon_np = recon.squeeze().cpu().numpy()
    target_np = target.squeeze().cpu().numpy()
    cv2.imwrite(
        os.path.join(output_dir, "phase", f"phase_{stem}.png"),
        np.uint8(np.clip(phase_np, 0.0, 1.0) * 255.0),
    )
    for folder, name, image in (
        ("reconstruction", f"recon_{stem}.png", recon_np ** 2),
        ("target", f"target_{image_tag}_{wavelength}nm.png", target_np ** 2),
    ):
        display = image / max(float(image.max()), 1.0e-12)
        cv2.imwrite(
            os.path.join(output_dir, folder, name),
            np.uint8(np.clip(display, 0.0, 1.0) * 255.0),
        )


def evaluate_wavelength(args, wavelength, checkpoint, device):
    image_tag = args.image.stem
    output_dir = (
        args.output_dir or HERE / "pic" / "eval" / DIMENSION_TAG / image_tag / f"{wavelength}nm"
    )
    if args.output_dir and len(args.wavelength) > 1:
        output_dir = args.output_dir / f"{wavelength}nm"
    os.makedirs(output_dir, exist_ok=True)
    save_images_enabled = not args.no_save_images
    if save_images_enabled:
        for folder in ("phase", "reconstruction", "target"):
            os.makedirs(os.path.join(output_dir, folder), exist_ok=True)

    model = load_model(wavelength, checkpoint, device)
    asm = ReconstructionASM(wavelength, (HEIGHT, WIDTH)).to(device).eval()
    criterion = ReconstructionLoss().to(device)
    rows = []
    label = f"sfo_{wavelength}nm"
    print(f"\n{wavelength} nm: {checkpoint}")
    print(f"Target: {args.image}")

    target = load_target(args.image, wavelength, device)
    target_np = target.squeeze().cpu().numpy()
    target_intensity_np = target_np ** 2
    target_intensity = target.square()
    for distance_mm in tqdm(args.distances, desc=f"{wavelength} nm", leave=False):
        distance = torch.tensor(
            [[float(distance_mm)]], dtype=torch.float32, device=device
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            phase = model(target_intensity, distance)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        phase_ms = (time.perf_counter() - start) * 1000.0
        with torch.inference_mode():
            loss, reconstruction = criterion(asm(phase, distance_mm), target)

        recon_np = reconstruction.squeeze().cpu().numpy()
        recon_intensity_np = recon_np ** 2
        amp_range = max(float(target_np.max() - target_np.min()), 1.0e-12)
        intensity_range = max(
            float(target_intensity_np.max() - target_intensity_np.min()),
            1.0e-12,
        )
        rows.append({
            "image": image_tag,
            "wavelength_nm": wavelength,
            "distance_mm": distance_mm,
            "objective_loss": float(loss.item()),
            "amplitude_mse": float(np.mean((recon_np - target_np) ** 2)),
            "amplitude_psnr_db": float(psnr(recon_np, target_np)),
            "amplitude_ssim": float(structural_similarity(
                target_np, recon_np, data_range=amp_range
            )),
            "intensity_mse": float(np.mean(
                (recon_intensity_np - target_intensity_np) ** 2
            )),
            "intensity_psnr_db": float(psnr(
                recon_intensity_np, target_intensity_np
            )),
            "intensity_ssim": float(structural_similarity(
                target_intensity_np,
                recon_intensity_np,
                data_range=intensity_range,
            )),
            "phase_generation_ms": phase_ms,
        })
        if save_images_enabled:
            save_images(
                output_dir, image_tag, wavelength, distance_mm,
                phase, reconstruction, target,
            )

    csv_path = os.path.join(output_dir, f"metrics_{label}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mat_path = os.path.join(output_dir, f"metrics_{label}.mat")
    numeric_keys = [key for key in rows[0] if key not in ("image", "image_path")]
    io.savemat(mat_path, {
        "metrics": np.array(
            [[row[key] for key in numeric_keys] for row in rows], dtype=np.float64
        ),
        "metric_names": np.array(numeric_keys, dtype=object),
        "image": image_tag,
        "image_path": str(args.image),
    })
    metric_names = (
        "objective_loss", "amplitude_mse", "amplitude_psnr_db",
        "amplitude_ssim", "intensity_mse", "intensity_psnr_db",
        "intensity_ssim", "phase_generation_ms",
    )
    summary = {
        "image": image_tag,
        "image_path": str(args.image),
        "wavelength_nm": wavelength,
        "distance_start_mm": args.distance_start,
        "distance_end_mm": args.distance_end,
        "distance_step_mm": args.distance_step,
    }
    for name in metric_names:
        summary[f"mean_{name}"] = float(np.mean([row[name] for row in rows]))
    io.savemat(os.path.join(output_dir, f"summary_{label}.mat"), summary)
    print(f"Metrics: {csv_path}")
    print(f"MAT data: {mat_path}")
    print(
        f"Mean objective={summary['mean_objective_loss']:.6f}, "
        f"amplitude PSNR={summary['mean_amplitude_psnr_db']:.4f} dB, "
        f"amplitude SSIM={summary['mean_amplitude_ssim']:.6f}"
    )


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type != "cuda":
        print("Warning: CUDA is unavailable; full-resolution ASM evaluation will be slow.")
    checkpoints = {wavelength: resolve_checkpoint(args, wavelength)
                   for wavelength in args.wavelength}
    for wavelength, checkpoint in checkpoints.items():
        evaluate_wavelength(args, wavelength, checkpoint, device)


if __name__ == "__main__":
    main()
