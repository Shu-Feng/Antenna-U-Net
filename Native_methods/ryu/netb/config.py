"""Fixed optical conditions and local paths for native Ryu NetB."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[2] / "data"
MODEL_PATH = HERE / "model_pth_saved" / "p_ryu_netb.pth"
CHECKPOINT_PATH = HERE / "checkpoints" / "latest.pth"
LOSS_DIR = HERE / "loss_curves"
PREVIEW_DIR = HERE / "pic" / "preview"
EVAL_DIR = HERE / "pic" / "eval"

GRID = (2160, 3840)
WAVELENGTH = 532e-9
PITCH = 3.6e-6
IMAGE_CHANNEL = 1
DEPTHS_MM = tuple(range(180, 231))
DEPTH_RANGE = (DEPTHS_MM[0] / 1000, DEPTHS_MM[-1] / 1000)
TRAIN_INDICES = range(100, 800)
VALID_INDICES = range(801, 901)
DEFAULT_LOSS = "aligned"
DEFAULT_PROPAGATION = "asm"


def training_paths():
    root = Path(
        os.environ.get("RYU_NETB_DATA_ROOT") or os.environ.get("RYU_DATA_ROOT")
        or DATA_DIR / "DIV2K"
    ).expanduser()
    paths = []
    for split, folder, subset in (
        ("TRAIN", "DIV2K_train_HR", "d1"),
        ("VALID", "DIV2K_valid_HR", "d2"),
    ):
        override = os.environ.get(f"RYU_NETB_{split}_DIR") or os.environ.get(f"RYU_{split}_DIR")
        default = root / folder
        if (default / subset).is_dir():
            default /= subset
        paths.append(Path(override).expanduser() if override else default)
    return tuple(paths)
