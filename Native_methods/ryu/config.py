"""Paths shared by native Ryu training and evaluation."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1] / "data"
MODEL_PATH = HERE / "model_pth_saved" / "p_ryu.pth"
CHECKPOINT_PATH = HERE / "checkpoints" / "latest.pth"


def training_paths():
    root = Path(os.environ.get("RYU_DATA_ROOT") or DATA_DIR / "DIV2K").expanduser()
    train = root / "DIV2K_train_HR"
    valid = root / "DIV2K_valid_HR"
    if (train / "d1").is_dir():
        train = train / "d1"
    if (valid / "d2").is_dir():
        valid = valid / "d2"
    return (
        Path(os.environ.get("RYU_TRAIN_DIR") or train).expanduser(),
        Path(os.environ.get("RYU_VALID_DIR") or valid).expanduser(),
    )


def weights_path(use_checkpoint=False):
    default = CHECKPOINT_PATH if use_checkpoint else MODEL_PATH
    return Path(os.environ.get("RYU_MODEL_PATH") or default).expanduser()
