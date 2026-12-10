"""Train native Ryu with a single depth embedding."""

import os
import random

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import io
from tqdm import trange

import model as ryu_model
import tools
from config import CHECKPOINT_PATH, HERE, MODEL_PATH, training_paths
from loss import HologramLoss, loss_description
from propagation import backend_description


# =====================================================================
# 开关区
# =====================================================================

# Loss: project-aligned or paper-style MSE + perceptual loss.
LOSS_MODE = "aligned"
OPTIMIZER_MODE = "aligned"
PROP_BACKEND = "asm"  # "asm" or "fresnel"

# Network configuration
NET_KWARGS = dict(
    in_channels=1,
    nf0=8,
    num_down=4,
    max_channels=128,
    fuse_mode="sum",         # "sum"（Ryu 原文形式） | "concat"（补强对照）
)

# 断点续训
CHECKPOINT_ENABLED = True
RESUME_FROM_CHECKPOINT = False

OUTPUT_TAG = "ryu"


# =====================================================================
# 实验设置（与 v11 完全同网格）
# =====================================================================

num = 40                  # epoch 数
# Exactly 700 images from d1: 0100.png..0799.png (end-exclusive 100..800).
TRAIN_IMAGE_START = 100
TRAIN_IMAGE_END = 800
trainnum = TRAIN_IMAGE_END - TRAIN_IMAGE_START
validnum = 100
WAVELENGTH = 532e-9
PITCH = 3.6e-6
IMAGE_CHANNEL = 1
n = 2160
m = 3840
z0 = 180e-3
interval = 1e-3
distance_values = [value * 1e-3 for value in range(180, 231)]
convert = False

LR_ALIGNED = 1e-3
LR_OFFICIAL = 1e-3        # Ryu 未报告 lr，沿用同值（差异声明写入文档）
lr = LR_ALIGNED if OPTIMIZER_MODE == "aligned" else LR_OFFICIAL

# Reproducibility for comparison against versions 5, 9.4 and 11_v2.
torch.cuda.manual_seed(12)
torch.manual_seed(12)
torch.cuda.manual_seed_all(12)

loss_list = []
valid_loss_list = []


# =====================================================================
# 路径
# =====================================================================
OUT_DIR = HERE
PHASE_DIR = HERE / "pic" / "preview"
FINAL_MODEL_PATH = MODEL_PATH
LOSS_MAT_PATH = HERE / "loss_curves" / "loss_ryu.mat"
LOSS_CURVE_PATH = LOSS_MAT_PATH.with_suffix(".png")
LOSS_TXT_PATH = LOSS_MAT_PATH.with_suffix(".txt")

trainpath, validpath = training_paths()
for path, indexes in (
    (trainpath, (TRAIN_IMAGE_START, TRAIN_IMAGE_END - 1)),
    (validpath, (801, 800 + validnum)),
):
    for index in indexes:
        image = path / f"{index:04d}.png"
        if not image.is_file():
            raise FileNotFoundError(
                f"DIV2K image not found: {image}. "
                "Set RYU_DATA_ROOT or RYU_TRAIN_DIR / RYU_VALID_DIR."
            )

for directory in (CHECKPOINT_PATH.parent, PHASE_DIR, FINAL_MODEL_PATH.parent, LOSS_MAT_PATH.parent):
    os.makedirs(directory, exist_ok=True)

RESUME_CHECKPOINT_PATH = CHECKPOINT_PATH


# =====================================================================
# 网络 / 损失 / 优化器
# =====================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = ryu_model.RyuNet(**NET_KWARGS).to(device)

recon_loss = HologramLoss(LOSS_MODE, PROP_BACKEND).to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=lr)

print("=" * 74)
print(net.describe())
print("-" * 74)
print(f"UNET_STYLE    (骨架写法) : {ryu_model.UNET_STYLE}")
print(f"UNET_BACKEND  (骨架来源) : {ryu_model.UNET_BACKEND}")
print(f"LOSS_MODE     (优化目标) : {LOSS_MODE}  -> {loss_description(LOSS_MODE)}")
print(f"OPTIMIZER_MODE(优化器)   : {OPTIMIZER_MODE}  -> Adam(lr={lr:g})")
print(f"PROP_BACKEND  (重建传播) : {PROP_BACKEND}  -> {backend_description(PROP_BACKEND)}")
print(f"输出目录                 : {OUT_DIR}")
print("=" * 74)


# =====================================================================
# 断点续训
# =====================================================================

def _to_float_list(value):
    values = np.asarray(value).squeeze()
    if values.ndim == 0:
        return [float(values)]
    return values.astype(float).tolist()


def load_loss_history():
    if not os.path.exists(LOSS_MAT_PATH):
        return loss_list, valid_loss_list
    history = io.loadmat(LOSS_MAT_PATH)
    return (_to_float_list(history.get("avgloss", loss_list)),
            _to_float_list(history.get("validloss", valid_loss_list)))


def save_loss_curve():
    if not loss_list and not valid_loss_list:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    if loss_list:
        ax.plot(range(1, len(loss_list) + 1), loss_list,
                label="Train Loss", linewidth=1.8)
    if valid_loss_list:
        ax.plot(range(1, len(valid_loss_list) + 1), valid_loss_list,
                label="Validation Loss", linewidth=1.8)
    ax.set(xlabel="Epoch", ylabel="Loss", title="Ryu Loss Curve")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(LOSS_CURVE_PATH, dpi=200)
    plt.close(fig)


def save_loss_txt():
    """Save train/validation loss for every completed epoch."""
    with open(LOSS_TXT_PATH, "w", encoding="utf-8") as file:
        file.write("epoch\ttrain_loss\tvalidation_loss\n")
        for epoch_index, (train_value, valid_value) in enumerate(
                zip(loss_list, valid_loss_list), start=1):
            file.write(f"{epoch_index}\t{train_value:.8f}\t{valid_value:.8f}\n")


def load_resume_state():
    if os.path.exists(FINAL_MODEL_PATH):
        final_state = torch.load(FINAL_MODEL_PATH, map_location=device)
        if isinstance(final_state, dict) and "model_state_dict" in final_state:
            net.load_state_dict(final_state["model_state_dict"])
            if "optimizer_state_dict" in final_state:
                optimizer.load_state_dict(final_state["optimizer_state_dict"])
            loaded_loss = final_state.get("loss_list", loss_list)
            loaded_valid = final_state.get("valid_loss_list", valid_loss_list)
            loaded_start = int(final_state.get("epoch", -1)) + 1
        else:
            net.load_state_dict(final_state)
            loaded_loss, loaded_valid = load_loss_history()
            loaded_start = min(len(loaded_loss), len(loaded_valid))
        print(f"Resumed model weights from {FINAL_MODEL_PATH} at epoch {loaded_start}")
        return loaded_loss, loaded_valid, loaded_start

    if os.path.exists(RESUME_CHECKPOINT_PATH):
        checkpoint = torch.load(RESUME_CHECKPOINT_PATH, map_location=device)
        net.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        loaded_loss = checkpoint.get("loss_list", loss_list)
        loaded_valid = checkpoint.get("valid_loss_list", valid_loss_list)
        loaded_start = int(checkpoint.get("epoch", -1)) + 1
        print(f"Resumed from {RESUME_CHECKPOINT_PATH} at epoch {loaded_start}")
        return loaded_loss, loaded_valid, loaded_start

    return loss_list, valid_loss_list, 0


start_epoch = 0
if RESUME_FROM_CHECKPOINT:
    loss_list, valid_loss_list, start_epoch = load_resume_state()
    save_loss_curve()
    save_loss_txt()


# =====================================================================
# Depth sampling
# =====================================================================

def sample_distances():
    """Sample one target depth per image; wavelength and pitch stay fixed."""
    values = [random.choice(distance_values) for _ in range(trainnum)]
    return values


# =====================================================================
# 训练循环
# =====================================================================

for epoch in trange(start_epoch, num):
    train_loss_sum = 0.0
    valid_loss_sum = 0.0
    epoch_distances = sample_distances()

    for i in range(trainnum):
        optimizer.zero_grad()

        z_current = epoch_distances[i]
        image_index = TRAIN_IMAGE_START + i
        flip = np.random.randint(0, 100)

        target_amp = tools.loadimage(
            path=trainpath,
            image_index=image_index,
            channel=IMAGE_CHANNEL,
            flip=flip,
            m=m,
            n=n,
            convert=convert,
            device=device,
        )
        input_complex = torch.complex(target_amp, torch.zeros_like(target_amp))

        if device.type == "cuda" and epoch == start_epoch and i == 0:
            torch.cuda.reset_peak_memory_stats()

        holo_phase = net(input_complex, z=z_current)
        loss, _ = recon_loss(
            holo_phase, target_amp, WAVELENGTH, z_current, PITCH)

        train_loss_sum += loss.item()
        loss.backward()
        optimizer.step()

        if device.type == "cuda" and epoch == start_epoch and i == 0:
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            print(f"\n[mem] first iteration peak = {peak:.2f} GB "
                  f"/ device {total:.1f} GB")

    avg_train_loss = train_loss_sum / trainnum
    print(f"Epoch {epoch + 1}/{num} - Train Loss: {avg_train_loss:.6f}")
    loss_list.append(avg_train_loss)

    with torch.no_grad():
        net.eval()
        for i in range(validnum):
            z_valid = random.choice(distance_values)
            image_index = 801 + i
            flip = np.random.randint(0, 100)

            target_amp = tools.loadimage(
                path=validpath,
                image_index=image_index,
                channel=IMAGE_CHANNEL,
                flip=flip,
                m=m,
                n=n,
                convert=convert,
                device=device,
            )
            input_complex = torch.complex(target_amp, torch.zeros_like(target_amp))
            holo_phase = net(input_complex, z=z_valid)
            valid_loss, _ = recon_loss(
                holo_phase, target_amp, WAVELENGTH, z_valid, PITCH)
            valid_loss_sum += valid_loss.item()

            if epoch % 10 == 0 and i == 38:
                phase_img = torch.squeeze(holo_phase)
                phase_norm = ((phase_img + torch.pi) % (2.0 * torch.pi)) / (
                    2.0 * torch.pi)
                cv2.imwrite(
                    os.path.join(PHASE_DIR, f"phase_{OUTPUT_TAG}_{epoch}.png"),
                    np.uint8(phase_norm.cpu().numpy() * 255),
                )
        net.train()

    avg_valid_loss = valid_loss_sum / validnum
    print(f"Epoch {epoch + 1}/{num} - Valid Loss: {avg_valid_loss:.6f}")
    valid_loss_list.append(avg_valid_loss)

    io.savemat(
        LOSS_MAT_PATH,
        {"avgloss": np.array(loss_list),
         "validloss": np.array(valid_loss_list)},
    )
    save_loss_curve()
    save_loss_txt()

    if CHECKPOINT_ENABLED:
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss_list": loss_list,
                "valid_loss_list": valid_loss_list,
                "config": {
                    "LOSS_MODE": LOSS_MODE,
                    "OPTIMIZER_MODE": OPTIMIZER_MODE,
                    "PROP_BACKEND": PROP_BACKEND,
                    "UNET_STYLE": ryu_model.UNET_STYLE,
                    "UNET_BACKEND": ryu_model.UNET_BACKEND,
                    "NET_KWARGS": NET_KWARGS,
                    "lr": lr,
                },
            },
            RESUME_CHECKPOINT_PATH,
        )


torch.save(net.state_dict(), FINAL_MODEL_PATH)
save_loss_curve()
save_loss_txt()
print(f"\nSaved final model to {FINAL_MODEL_PATH}")
print(f"Loss history (.mat) at {LOSS_MAT_PATH}")
print(f"Loss curve (.png) at {LOSS_CURVE_PATH}")
print(f"Loss values (.txt) at {LOSS_TXT_PATH}")
