"""Train the Net-B cascade on the shared comparison grid."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import io
from tqdm import trange

import model as netb_model
import tools
from config import (GRID, NET_KWARGS, OUTPUT_TAG, PITCH_VALUES, TRAIN_DISTANCES,
                    WAVELENGTH_TO_CHANNEL, WAVELENGTHS)
from loss import HologramLoss, build_loss, loss_description
from propagation import backend_description

LOSS_MODE = "aligned"
PROP_BACKEND = "asm"

TOTAL_EPOCHS = 40
LR = 1e-3

TRAIN_IMAGE_START = 100
TRAIN_IMAGE_END = 800
trainnum = TRAIN_IMAGE_END - TRAIN_IMAGE_START
validnum = 100
valid_image_start = 801

n, m = GRID
convert = False

CHECKPOINT_ENABLED = True
RESUME_FROM_CHECKPOINT = False

torch.cuda.manual_seed(12)
torch.manual_seed(12)
torch.cuda.manual_seed_all(12)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       f"out_{OUTPUT_TAG}")
CHECKPOINT_DIR = os.path.join(OUT_DIR, "checkpoints")
PHASE_DIR = os.path.join(OUT_DIR, "phase_maps")
FINAL_MODEL_PATH = os.path.join(OUT_DIR, f"p_{OUTPUT_TAG}.pth")
RESUME_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "latest.pth")
LOSS_MAT_PATH = os.path.join(OUT_DIR, f"avgloss_{OUTPUT_TAG}.mat")
LOSS_CURVE_PATH = os.path.join(OUT_DIR, f"loss_curve_{OUTPUT_TAG}.png")
LOSS_TXT_PATH = os.path.join(OUT_DIR, f"loss_values_{OUTPUT_TAG}.txt")

trainpath = r"D:\EXPERIMENTS\Li-XZ\DIV2K\DIV2K_train_HR\d1"
validpath = r"D:\EXPERIMENTS\Li-XZ\DIV2K\DIV2K_valid_HR\d2"

for directory in (OUT_DIR, CHECKPOINT_DIR, PHASE_DIR):
    os.makedirs(directory, exist_ok=True)

loss_list = []
valid_loss_list = []

net = netb_model.RyuHoloNet(**NET_KWARGS).cuda()
criterion = HologramLoss(build_loss(LOSS_MODE), PROP_BACKEND).cuda()
optimizer = torch.optim.Adam(net.parameters(), lr=LR)

print("=" * 72)
print(net.describe())
print("-" * 72)
print(f"LOSS_MODE    : {LOSS_MODE}  -> {loss_description(LOSS_MODE)}")
print(f"PROP_BACKEND : {PROP_BACKEND}  -> {backend_description(PROP_BACKEND)}")
print(f"output dir   : {OUT_DIR}")
print("=" * 72)


def sample_train_conditions():
    grid = [(wl, pitch) for wl in WAVELENGTHS for pitch in PITCH_VALUES]
    epoch_conditions = grid * (trainnum // len(grid)) + grid[:trainnum % len(grid)]
    random.shuffle(epoch_conditions)
    return [(random.choice(TRAIN_DISTANCES), wl, pitch) for wl, pitch in epoch_conditions]


def save_loss_curve():
    fig, ax = plt.subplots(figsize=(8, 5))
    if loss_list:
        ax.plot(range(1, len(loss_list) + 1), loss_list,
                label="Train Loss", linewidth=1.8)
    if valid_loss_list:
        ax.plot(range(1, len(valid_loss_list) + 1), valid_loss_list,
                label="Validation Loss", linewidth=1.8)
    ax.set(xlabel="Epoch", ylabel="Loss", title="Net-B loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(LOSS_CURVE_PATH, dpi=200)
    plt.close(fig)


def save_loss_txt():
    with open(LOSS_TXT_PATH, "w", encoding="utf-8") as file:
        file.write("epoch\ttrain_loss\tvalidation_loss\n")
        for epoch_index, (train_value, valid_value) in enumerate(
                zip(loss_list, valid_loss_list), start=1):
            file.write(f"{epoch_index}\t{train_value:.8f}\t{valid_value:.8f}\n")


def load_resume_state():
    if os.path.exists(FINAL_MODEL_PATH):
        final_state = torch.load(FINAL_MODEL_PATH)
        net.load_state_dict(final_state["model_state_dict"])
        optimizer.load_state_dict(final_state["optimizer_state_dict"])
        loaded_loss = final_state.get("loss_list", loss_list)
        loaded_valid = final_state.get("valid_loss_list", valid_loss_list)
        loaded_start = int(final_state.get("epoch", -1)) + 1
        print(f"resumed from {FINAL_MODEL_PATH} at epoch {loaded_start}")
        return loaded_loss, loaded_valid, loaded_start

    if os.path.exists(RESUME_CHECKPOINT_PATH):
        checkpoint = torch.load(RESUME_CHECKPOINT_PATH)
        net.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        loaded_loss = checkpoint.get("loss_list", loss_list)
        loaded_valid = checkpoint.get("valid_loss_list", valid_loss_list)
        loaded_start = int(checkpoint.get("epoch", -1)) + 1
        print(f"resumed from {RESUME_CHECKPOINT_PATH} at epoch {loaded_start}")
        return loaded_loss, loaded_valid, loaded_start

    return loss_list, valid_loss_list, 0


start_epoch = 0
if RESUME_FROM_CHECKPOINT:
    loss_list, valid_loss_list, start_epoch = load_resume_state()
    save_loss_curve()
    save_loss_txt()

for epoch in trange(start_epoch, TOTAL_EPOCHS):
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
            path=trainpath, image_index=image_index, channel=channel,
            flip=flip, m=m, n=n, convert=convert)
        input_complex = torch.complex(target_amp, torch.zeros_like(target_amp))

        if epoch == start_epoch and i == 0:
            torch.cuda.reset_peak_memory_stats()

        holo_phase = net(input_complex, z=z_current,
                         wavelength=wl_current, pitch=pitch_current)
        loss, _ = criterion(holo_phase, target_amp, wl_current,
                            z_current, pitch_current)

        train_loss_sum += loss.item()
        loss.backward()
        optimizer.step()

        if epoch == start_epoch and i == 0:
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            print(f"\n[mem] first iteration peak = {peak:.2f} GB "
                  f"/ device {total:.1f} GB")

    avg_train_loss = train_loss_sum / trainnum
    print(f"Epoch {epoch + 1}/{TOTAL_EPOCHS} - Train Loss: {avg_train_loss:.6f}")
    loss_list.append(avg_train_loss)

    with torch.no_grad():
        net.eval()
        for i in range(validnum):
            z_valid = random.choice(TRAIN_DISTANCES)
            wl_valid = random.choice(WAVELENGTHS)
            channel = WAVELENGTH_TO_CHANNEL[int(round(wl_valid * 1e9))]
            pitch_valid = random.choice(PITCH_VALUES)
            image_index = valid_image_start + i
            flip = np.random.randint(0, 100)

            target_amp = tools.loadimage(
                path=validpath, image_index=image_index, channel=channel,
                flip=flip, m=m, n=n, convert=convert)
            input_complex = torch.complex(target_amp, torch.zeros_like(target_amp))
            holo_phase = net(input_complex, z=z_valid,
                             wavelength=wl_valid, pitch=pitch_valid)
            valid_loss, _ = criterion(holo_phase, target_amp, wl_valid,
                                      z_valid, pitch_valid)
            valid_loss_sum += valid_loss.item()

            if epoch % 10 == 0 and i == 38:
                phase_img = torch.squeeze(holo_phase)
                phase_norm = ((phase_img + torch.pi) % (2.0 * torch.pi)) / (
                    2.0 * torch.pi)
                cv2.imwrite(
                    os.path.join(PHASE_DIR, f"phase_{OUTPUT_TAG}_{epoch}.png"),
                    np.uint8(phase_norm.cpu().numpy() * 255))
        net.train()

    avg_valid_loss = valid_loss_sum / validnum
    print(f"Epoch {epoch + 1}/{TOTAL_EPOCHS} - Valid Loss: {avg_valid_loss:.6f}")
    valid_loss_list.append(avg_valid_loss)

    io.savemat(LOSS_MAT_PATH, {"avgloss": np.array(loss_list),
                               "validloss": np.array(valid_loss_list)})
    save_loss_curve()
    save_loss_txt()

    if CHECKPOINT_ENABLED:
        torch.save({
            "epoch": epoch,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss_list": loss_list,
            "valid_loss_list": valid_loss_list,
            "config": {
                "LOSS_MODE": LOSS_MODE,
                "PROP_BACKEND": PROP_BACKEND,
                "WAVELENGTHS": WAVELENGTHS,
                "PITCH_VALUES": PITCH_VALUES,
                "NET_KWARGS": NET_KWARGS,
                "lr": LR,
            },
        }, RESUME_CHECKPOINT_PATH)

torch.save(net.state_dict(), FINAL_MODEL_PATH)
save_loss_curve()
save_loss_txt()
print(f"\nSaved final model to {FINAL_MODEL_PATH}")
