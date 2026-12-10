"""Optical settings and paths shared by native SFO training and evaluation."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1] / "data"
HEIGHT, WIDTH = 2160, 3840
PITCH_MM = 3.60e-3
N_EMBED = KERNEL_DIM = 528
DIMENSION_TAG = f"{N_EMBED}x{KERNEL_DIM}"
CENTER_DISTANCE_MM = 205.0
DISTANCE_VALUES_MM = tuple(range(180, 231))
WAVELENGTH_ORDER_NM = (532, 473, 660)
WAVELENGTH_TO_CHANNEL = {473: 0, 532: 1, 660: 2}


def stage_paths(wavelength):
    suffix = f"{int(wavelength)}nm_{DIMENSION_TAG}"
    tag = f"sfo_{suffix}"
    checkpoints = HERE / "checkpoints" / suffix
    preview = HERE / "pic" / "preview" / suffix
    return {
        "tag": tag,
        "wavelength_nm": float(wavelength),
        "model_path": HERE / "model_pth_saved" / f"p_{tag}.pth",
        "resume_checkpoint_path": checkpoints / "latest.pth",
        "best_checkpoint_path": checkpoints / "best.pth",
        "loss_mat_path": HERE / "loss_curves" / f"loss_{tag}.mat",
        "loss_curve_path": HERE / "loss_curves" / f"loss_{tag}.png",
        "phase_dir": preview / "phase",
        "recon_dir": preview / "reconstruction",
    }


def training_paths():
    root = Path(os.environ.get("SFO_DATA_ROOT") or DATA_DIR / "DIV2K").expanduser()
    train, valid = root / "DIV2K_train_HR", root / "DIV2K_valid_HR"
    if (train / "d1").is_dir():
        train /= "d1"
    if (valid / "d2").is_dir():
        valid /= "d2"
    return (
        Path(os.environ.get("SFO_TRAIN_DIR") or train).expanduser(),
        Path(os.environ.get("SFO_VALID_DIR") or valid).expanduser(),
    )
