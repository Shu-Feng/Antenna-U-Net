"""Paths shared by native CNH training and evaluation."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1] / "data"
MODEL_PATH = HERE / "model_pth_saved" / "p_cnh.pth"
CHECKPOINT_PATH = HERE / "checkpoints" / "latest.pth"


def training_paths():
    root = Path(os.environ.get("CNH_DATA_ROOT") or DATA_DIR / "DIV2K").expanduser()
    train = root / "DIV2K_train_HR"
    valid = root / "DIV2K_valid_HR"
    if (train / "d1").is_dir():
        train = train / "d1"
    if (valid / "d2").is_dir():
        valid = valid / "d2"
    elif not valid.is_dir() and (train / "0801.png").is_file():
        valid = train
    return (
        Path(os.environ.get("CNH_TRAIN_DIR") or train).expanduser(),
        Path(os.environ.get("CNH_VALID_DIR") or valid).expanduser(),
    )


def eval_paths():
    image = Path(os.environ.get("CNH_IMG_PATH") or DATA_DIR / "0815.jpg").expanduser()
    if not image.is_file():
        raise FileNotFoundError(f"CNH image not found: {image}. Set CNH_IMG_PATH.")
    override = os.environ.get("CNH_MODEL_PATH")
    if override:
        model = Path(override).expanduser()
        if not model.is_file():
            raise FileNotFoundError(f"CNH_MODEL_PATH does not exist: {model}")
        return str(image), str(model), "CNH_MODEL_PATH"
    if MODEL_PATH.is_file():
        return str(image), str(MODEL_PATH), "final weights"
    if CHECKPOINT_PATH.is_file():
        return str(image), str(CHECKPOINT_PATH), "training checkpoint"
    raise FileNotFoundError(
        f"CNH weights not found: {MODEL_PATH} or {CHECKPOINT_PATH}. "
        "Run train.py or set CNH_MODEL_PATH."
    )
