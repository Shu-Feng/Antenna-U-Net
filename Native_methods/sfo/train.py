"""Train a separate SFO model for each wavelength."""

import argparse
import os

# Keep the source environment's OpenMP workaround before numerical imports.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import random
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import io
from tqdm import trange

from config import (
    CENTER_DISTANCE_MM, DISTANCE_VALUES_MM, HEIGHT, KERNEL_DIM, N_EMBED,
    PITCH_MM, WAVELENGTH_ORDER_NM, WAVELENGTH_TO_CHANNEL, WIDTH,
    stage_paths, training_paths,
)
from loss import GRADIENT_WEIGHT, NPCC_WEIGHT, ReconstructionLoss
from model.FourierNet import Flex_FourierNet
from propagation import ReconstructionASM
import tools


# Training setup
NUM_EPOCHS = 40
TRAIN_IMAGE_START = 100
VALID_IMAGE_START = 801
TRAIN_SAMPLES_PER_EPOCH = 700
VALID_SAMPLES_PER_EPOCH = 100

LEARNING_RATE = 1.0e-3
LR_DECAY = True
LR_GAMMA = 0.95
LR_STEP_ITERATIONS = 500
CONVERT = False

CHECKPOINT_ENABLED = True
SAVE_TRAIN_PREVIEW = True
PREVIEW_EVERY_EPOCHS = 10

SEED = 12


def load_sample(path, image_index, wavelength_nm, flip, device):
    channel = WAVELENGTH_TO_CHANNEL[int(round(wavelength_nm))]
    target_amp = tools.loadimage(
        path=path,
        image_index=image_index,
        channel=channel,
        flip=flip,
        m=WIDTH,
        n=HEIGHT,
        convert=CONVERT,
        device=device,
    )
    return target_amp.to(device=device, dtype=torch.float32)


def measure_phase_generation(net, target_intensity, distance):
    if distance.is_cuda:
        torch.cuda.synchronize(distance.device)
    start = time.perf_counter()
    phase = net(target_intensity, distance)
    if distance.is_cuda:
        torch.cuda.synchronize(distance.device)
    return phase, (time.perf_counter() - start) * 1000.0


def build_model(wavelength_nm, device):
    return Flex_FourierNet(
        wl=float(wavelength_nm),
        center_distance=CENTER_DISTANCE_MM,
        pitch=PITCH_MM,
        n_embed=N_EMBED,
        kernel_dim=KERNEL_DIM,
        resolution=(HEIGHT, WIDTH),
    ).to(device)


def save_loss_history(cfg, train_losses, valid_losses):
    io.savemat(
        cfg["loss_mat_path"],
        {"avgloss": np.asarray(train_losses), "validloss": np.asarray(valid_losses)},
    )
    if not train_losses and not valid_losses:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    if train_losses:
        ax.plot(range(1, len(train_losses) + 1), train_losses,
                label="Train Loss", linewidth=1.8)
    if valid_losses:
        ax.plot(range(1, len(valid_losses) + 1), valid_losses,
                label="Validation Loss", linewidth=1.8)
    ax.set(xlabel="Epoch", ylabel="Loss",
           title=f"SFO {cfg['wavelength_nm']:.0f} nm Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg["loss_curve_path"], dpi=200)
    plt.close(fig)


def _to_float_list(value):
    values = np.asarray(value).squeeze()
    if values.ndim == 0:
        return [float(values)]
    return values.astype(float).tolist()


def load_resume_state(cfg, net, optimizer, scheduler, device):
    """Resume an unfinished wavelength from its own latest checkpoint."""
    checkpoint_path = cfg["resume_checkpoint_path"]
    if checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        net.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if LR_DECAY and checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        train_losses = _to_float_list(
            checkpoint.get("loss_list", checkpoint.get("train_losses", []))
        )
        valid_losses = _to_float_list(
            checkpoint.get("valid_loss_list", checkpoint.get("valid_losses", []))
        )
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        print(f"Resumed from {checkpoint_path} at epoch {start_epoch}")
        return train_losses, valid_losses, start_epoch

    print("No checkpoint for this stage; starting fresh.")
    return [], [], 0


def save_preview_images(cfg, phase, reconstruction, epoch, distance_mm):
    wavelength_label = int(round(cfg["wavelength_nm"]))
    distance_label = int(round(distance_mm))
    phase_norm = ((phase.squeeze() + torch.pi) % (2.0 * torch.pi)) / (2.0 * torch.pi)
    cv2.imwrite(
        os.path.join(
            cfg["phase_dir"],
            f"phase_{cfg['tag']}_epoch{epoch + 1}_"
            f"{wavelength_label}nm_{distance_label}mm.png",
        ),
        np.uint8(np.clip(phase_norm.detach().cpu().numpy(), 0.0, 1.0) * 255.0),
    )

    recon_amp = reconstruction.squeeze().detach().cpu().numpy()
    recon_intensity = recon_amp * recon_amp
    recon_image = recon_intensity / max(float(recon_intensity.max()), 1.0e-12)
    cv2.imwrite(
        os.path.join(
            cfg["recon_dir"],
            f"recon_{cfg['tag']}_epoch{epoch + 1}_"
            f"{wavelength_label}nm_{distance_label}mm.png",
        ),
        np.uint8(np.clip(recon_image, 0.0, 1.0) * 255.0),
    )


def train_one_wavelength(cfg, device, train_path, valid_path):
    wl = cfg["wavelength_nm"]
    # Seed each stage independently.
    torch.cuda.manual_seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    net = build_model(wl, device)
    criterion = ReconstructionLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=1, gamma=LR_GAMMA
    )
    reconstruction_asm = ReconstructionASM(wl, (HEIGHT, WIDTH)).to(device).eval()
    print(f"\n===== Stage {cfg['tag']} =====")
    print("ASM backend: original ASM_split; batch size: 1")
    print(
        "Energy calibration ON, "
        f"StepLR(gamma={LR_GAMMA}, every {LR_STEP_ITERATIONS} it) "
        f"{'ON' if LR_DECAY else 'OFF'}, n_embed=kernel_dim={N_EMBED}"
    )
    print(
        f"Fixed condition: wavelength={wl:.0f} nm, "
        f"pitch={PITCH_MM * 1e3:.2f} um, "
        f"distance {DISTANCE_VALUES_MM[0]}-{DISTANCE_VALUES_MM[-1]} mm "
        f"(center {CENTER_DISTANCE_MM:.0f} mm)"
    )

    for directory in (
        cfg["model_path"].parent, cfg["resume_checkpoint_path"].parent,
        cfg["loss_mat_path"].parent, cfg["phase_dir"], cfg["recon_dir"],
    ):
        directory.mkdir(parents=True, exist_ok=True)

    train_losses, valid_losses, start_epoch = load_resume_state(
        cfg, net, optimizer, scheduler, device
    )
    global_step = start_epoch * TRAIN_SAMPLES_PER_EPOCH
    # Keep the earlier best when resuming.
    best_valid_loss = min(valid_losses) if valid_losses else float("inf")

    for epoch in trange(start_epoch, NUM_EPOCHS):
        net.train()
        train_sum = 0.0
        phase_time_sum = 0.0

        for index in range(TRAIN_SAMPLES_PER_EPOCH):
            optimizer.zero_grad(set_to_none=True)
            distance_mm = random.choice(DISTANCE_VALUES_MM)
            target_amp = load_sample(
                train_path,
                TRAIN_IMAGE_START + index,
                wl,
                np.random.randint(0, 100),
                device,
            )
            distance = torch.tensor(
                [[distance_mm]], device=device, dtype=torch.float32
            )

            phase, phase_time_ms = measure_phase_generation(
                net, target_amp.square(), distance
            )
            phase_time_sum += phase_time_ms
            loss, _ = criterion(reconstruction_asm(phase, distance_mm), target_amp)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at epoch={epoch}, sample={index}, "
                    f"wavelength={wl}, distance={distance_mm}"
                )
            loss.backward()
            optimizer.step()
            train_sum += loss.item()

            global_step += 1
            if LR_DECAY and global_step % LR_STEP_ITERATIONS == 0:
                scheduler.step()

        train_mean = train_sum / TRAIN_SAMPLES_PER_EPOCH
        train_losses.append(train_mean)
        print(
            f"Epoch {epoch + 1}/{NUM_EPOCHS} - Train Loss: {train_mean:.6f} - "
            f"LR: {optimizer.param_groups[0]['lr']:.3e} - "
            f"Phase Generation Time: {phase_time_sum / TRAIN_SAMPLES_PER_EPOCH:.3f} ms"
        )

        net.eval()
        valid_sum = 0.0
        with torch.no_grad():
            for index in range(VALID_SAMPLES_PER_EPOCH):
                distance_mm = random.choice(DISTANCE_VALUES_MM)
                target_amp = load_sample(
                    valid_path,
                    VALID_IMAGE_START + index,
                    wl,
                    np.random.randint(0, 100),
                    device,
                )
                distance = torch.tensor(
                    [[distance_mm]], device=device, dtype=torch.float32
                )
                phase = net(target_amp.square(), distance)
                loss, reconstruction = criterion(reconstruction_asm(phase, distance_mm), target_amp)
                valid_sum += loss.item()

                if (
                    SAVE_TRAIN_PREVIEW
                    and (epoch + 1) % PREVIEW_EVERY_EPOCHS == 0
                    and index == 38
                ):
                    save_preview_images(cfg, phase, reconstruction, epoch, distance_mm)

        valid_mean = valid_sum / VALID_SAMPLES_PER_EPOCH
        valid_losses.append(valid_mean)
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS} - Valid Loss: {valid_mean:.6f}")
        save_loss_history(cfg, train_losses, valid_losses)

        if valid_mean < best_valid_loss:
            best_valid_loss = valid_mean
            if CHECKPOINT_ENABLED:
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": net.state_dict(),
                        "valid_loss": valid_mean,
                        "config": {"OUTPUT_TAG": cfg["tag"],
                                   "WAVELENGTH_NM": wl,
                                   "N_EMBED": N_EMBED,
                                   "KERNEL_DIM": KERNEL_DIM},
                    },
                    cfg["best_checkpoint_path"],
                )
            print(
                f"  New best valid loss {valid_mean:.6f} "
                f"-> saved {cfg['best_checkpoint_path']}"
            )

        if CHECKPOINT_ENABLED:
            checkpoint_state = {
                "epoch": epoch,
                "model_state_dict": net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if LR_DECAY else None,
                "loss_list": train_losses,
                "valid_loss_list": valid_losses,
                "config": {
                    "OUTPUT_TAG": cfg["tag"],
                    "WAVELENGTH_NM": wl,
                    "PITCH_MM": PITCH_MM,
                    "LEARNING_RATE": LEARNING_RATE,
                    "LR_DECAY": LR_DECAY,
                    "LR_GAMMA": LR_GAMMA,
                    "ENERGY_CALIBRATION": True,
                    "N_EMBED": N_EMBED,
                    "KERNEL_DIM": KERNEL_DIM,
                    "NPCC_WEIGHT": NPCC_WEIGHT,
                    "GRADIENT_WEIGHT": GRADIENT_WEIGHT,
                    "ASM_BACKEND": "original prop_v2.ASM_split",
                },
            }
            torch.save(checkpoint_state, cfg["resume_checkpoint_path"])

    torch.save(net.state_dict(), cfg["model_path"])
    save_loss_history(cfg, train_losses, valid_losses)
    print(f"Stage {cfg['tag']} done. Model at {cfg['model_path']}")
    print(f"Loss history (.mat) at {cfg['loss_mat_path']}")
    print(f"Loss curve (.png)   at {cfg['loss_curve_path']}")


def train(wavelengths=WAVELENGTH_ORDER_NM):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("Warning: CUDA is unavailable; full-resolution training will be very slow.")

    paths = None
    for wavelength_nm in dict.fromkeys(wavelengths):
        cfg = stage_paths(wavelength_nm)
        if cfg["model_path"].is_file():
            print(
                f"Stage {cfg['tag']} already completed "
                f"({cfg['model_path']} exists); skipping."
            )
            continue
        if paths is None:
            paths = training_paths()
            for directory, start, count in (
                (paths[0], TRAIN_IMAGE_START, TRAIN_SAMPLES_PER_EPOCH),
                (paths[1], VALID_IMAGE_START, VALID_SAMPLES_PER_EPOCH),
            ):
                for index in range(start, start + count):
                    path = directory / f"{index:04d}.png"
                    if not path.is_file():
                        raise FileNotFoundError(
                            f"DIV2K image not found: {path}. "
                            "Set SFO_DATA_ROOT or SFO_TRAIN_DIR / SFO_VALID_DIR."
                        )
        train_one_wavelength(cfg, device, *paths)

    print("\nAll wavelength stages processed.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wavelength", type=int, choices=WAVELENGTH_ORDER_NM,
                        nargs="+", default=WAVELENGTH_ORDER_NM)
    train(parser.parse_args(argv).wavelength)


if __name__ == "__main__":
    main()
