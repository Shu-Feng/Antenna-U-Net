"""
Depth-conditioned single-U-Net baseline: training script.
OPTIMIZER_MODE "aligned"（Adam 1e-3）| "official"
PROP_BACKEND   "asm"（ASM_Band_limit）| "fresnel"
"""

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
from ASM import ASM_Band_limit
from loss import build_loss, loss_description, HologramLoss
from propagation import backend_description


# =====================================================================
# =====================================================================

# loss choice: aligned = same as ours; official = original MSE + 0.25*VGG
LOSS_MODE = "aligned"

# learning rate
OPTIMIZER_MODE = "aligned"

PROP_BACKEND = "asm"

NET_KWARGS = dict(
    in_channels=1,
    nf0=8,
    num_down=4,
    max_channels=128,
    fuse_mode="sum",
)

CHECKPOINT_ENABLED = True
RESUME_FROM_CHECKPOINT = False

OUTPUT_TAG = "ryu_based"


# =====================================================================
# =====================================================================

num = 40
# Exactly 700 images from d1: 0100.png..0799.png (end-exclusive 100..800).
TRAIN_IMAGE_START = 100
TRAIN_IMAGE_END = 800
trainnum = TRAIN_IMAGE_END - TRAIN_IMAGE_START
validnum = 100
WAVELENGTHS = [473e-9, 532e-9, 660e-9]
PITCH_VALUES = [3.6e-6, 3.74e-6]
WAVELENGTH_TO_CHANNEL = {473: 0, 532: 1, 660: 2}
n = 2160
m = 3840
z0 = 180e-3
interval = 1e-3
distance_values = [value * 1e-3 for value in range(180, 231)]
convert = False

LR_ALIGNED = 1e-3
LR_OFFICIAL = 1e-3
lr = LR_ALIGNED if OPTIMIZER_MODE == "aligned" else LR_OFFICIAL

# Reproducibility for comparison against versions 5, 9.4 and 11_v2.
torch.cuda.manual_seed(12)
torch.manual_seed(12)
torch.cuda.manual_seed_all(12)

loss_list = []
valid_loss_list = []


# =====================================================================
# =====================================================================
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       f"out_{OUTPUT_TAG}")
CHECKPOINT_DIR = os.path.join(OUT_DIR, "checkpoints")
PHASE_DIR = os.path.join(OUT_DIR, "phase_maps")
FINAL_MODEL_PATH = os.path.join(OUT_DIR, "p_ryu_based.pth")
LOSS_MAT_PATH = os.path.join(OUT_DIR, f"avglos_{OUTPUT_TAG}.mat")
LOSS_CURVE_PATH = os.path.join(OUT_DIR, f"loss_curve_{OUTPUT_TAG}.png")

trainpath = r"D:\EXPERIMENTS\Li-XZ\DIV2K\DIV2K_train_HR\d1"
validpath = r"D:\EXPERIMENTS\Li-XZ\DIV2K\DIV2K_valid_HR\d2"

for directory in (OUT_DIR, CHECKPOINT_DIR, PHASE_DIR):
    os.makedirs(directory, exist_ok=True)

RESUME_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "latest.pth")


# =====================================================================
# optimizer
# =====================================================================

net = ryu_model.RyuHoloNet(**NET_KWARGS).cuda()

criterion = HologramLoss(build_loss(LOSS_MODE), PROP_BACKEND).cuda()
optimizer = torch.optim.Adam(net.parameters(), lr=lr)

print("=" * 74)
print(net.describe())
print("-" * 74)
print(f"UNET_STYLE    (backbone style) : {ryu_model.UNET_STYLE}")
print(f"UNET_BACKEND  (backbone source) : {ryu_model.UNET_BACKEND}")
print(f"LOSS_MODE     (objective) : {LOSS_MODE}  -> {loss_description(LOSS_MODE)}")
print(f"OPTIMIZER_MODE(optimizer)   : {OPTIMIZER_MODE}  -> Adam(lr={lr:g})")
print(f"PROP_BACKEND  (propagation) : {PROP_BACKEND}  -> {backend_description(PROP_BACKEND)}")
print(f"output dir               : {OUT_DIR}")
print("=" * 74)


# =====================================================================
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
    ax.set(xlabel="Epoch", ylabel="Loss", title="HoloNet baseline loss curve")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(LOSS_CURVE_PATH, dpi=200)
    plt.close(fig)


def load_resume_state():
    if os.path.exists(FINAL_MODEL_PATH):
        final_state = torch.load(FINAL_MODEL_PATH)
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
        checkpoint = torch.load(RESUME_CHECKPOINT_PATH)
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


# =====================================================================
# =====================================================================

def sample_train_conditions():
    """Balance the wavelength / pitch grid within an epoch, sample depth."""
    grid = [(wl, pitch) for wl in WAVELENGTHS for pitch in PITCH_VALUES]
    epoch_conditions = grid * (trainnum // len(grid)) + grid[:trainnum % len(grid)]
    random.shuffle(epoch_conditions)
    return [(random.choice(distance_values), wl, pitch)
            for wl, pitch in epoch_conditions]


# =====================================================================
# =====================================================================

for epoch in trange(start_epoch, num):
    train_loss_sum = 0.0
    valid_loss_sum = 0.0
    epoch_conditions = sample_train_conditions()

    for i in range(trainnum):
        optimizer.zero_grad()

        z_current, wl_current, pitch_current = epoch_conditions[i]
        channel = WAVELENGTH_TO_CHANNEL[int(round(wl_current * 1e9))]
        image_index = TRAIN_IMAGE_START + i
        flip = np.random.randint(0, 100)

        target_amp = tools.loadimage(
            path=trainpath,
            image_index=image_index,
            channel=channel,
            flip=flip,
            m=m,
            n=n,
            convert=convert,
        )
        input_complex = torch.complex(target_amp, torch.zeros_like(target_amp))

        if epoch == start_epoch and i == 0:
            torch.cuda.reset_peak_memory_stats()

        holo_phase = net(input_complex, wavelength=wl_current,
                         z=z_current, pitch=pitch_current)
        loss, _ = criterion(
            holo_phase, target_amp, wl_current, z_current, pitch_current)

        train_loss_sum += loss.item()
        loss.backward()
        optimizer.step()

        if epoch == start_epoch and i == 0:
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
            wl_valid = random.choice(WAVELENGTHS)
            pitch_valid = random.choice(PITCH_VALUES)
            channel = WAVELENGTH_TO_CHANNEL[int(round(wl_valid * 1e9))]
            image_index = 801 + i
            flip = np.random.randint(0, 100)

            target_amp = tools.loadimage(
                path=validpath,
                image_index=image_index,
                channel=channel,
                flip=flip,
                m=m,
                n=n,
                convert=convert,
            )
            input_complex = torch.complex(target_amp, torch.zeros_like(target_amp))
            holo_phase = net(input_complex, wavelength=wl_valid,
                             z=z_valid, pitch=pitch_valid)
            valid_loss, _ = criterion(
                holo_phase, target_amp, wl_valid, z_valid, pitch_valid)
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
                    "WAVELENGTHS": WAVELENGTHS,
                    "PITCH_VALUES": PITCH_VALUES,
                    "lr": lr,
                },
            },
            RESUME_CHECKPOINT_PATH,
        )


torch.save(net.state_dict(), FINAL_MODEL_PATH)
save_loss_curve()
print(f"\nSaved final model to {FINAL_MODEL_PATH}")
print(f"Loss curve (.mat) at {LOSS_MAT_PATH}")
