"""

"""

import os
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

from model.FourierNet import Flex_FourierNet
import tools
from loss import build_loss
from propagation import get_backend, propagate_phase


torch.cuda.manual_seed(12)
torch.manual_seed(12)
torch.cuda.manual_seed_all(12)
random.seed(12)
np.random.seed(12)


NUM_EPOCHS = 40
TRAIN_IMAGE_START = 100
TRAIN_SAMPLES_PER_EPOCH = 700
VALID_SAMPLES_PER_EPOCH = 100
HEIGHT = 2160
WIDTH = 3840

WAVELENGTH_VALUES_NM = (473.0, 532.0, 660.0)
PITCH_VALUES_MM = (3.60e-3, 3.74e-3)
WAVELENGTH_TO_CHANNEL = {473: 0, 532: 1, 660: 2}
DISTANCE_VALUES_MM = tuple(range(180, 231))
CENTER_DISTANCE_MM = 205.0

LEARNING_RATE = 1.0e-3
NPCC_WEIGHT = 0.1
GRADIENT_WEIGHT = 0.05
# loss choice: aligned = same as ours; official = original SFO Merge2
LOSS_MODE = "aligned"
CONVERT = False

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_TAG = "sfo_based"
OUT_DIR = os.path.join(HERE, f"out_{OUTPUT_TAG}")
CHECKPOINT_DIR = os.path.join(OUT_DIR, "checkpoints")
PHASE_DIR = os.path.join(OUT_DIR, "phase_maps")
RECON_DIR = os.path.join(OUT_DIR, "recon_maps")

TRAIN_PATH = r"D:\EXPERIMENTS\Li-XZ\DIV2K\DIV2K_train_HR\d1"
VALID_PATH = r"D:\EXPERIMENTS\Li-XZ\DIV2K\DIV2K_valid_HR\d2"
MODEL_PATH = os.path.join(OUT_DIR, "p_sfo_based.pth")
LEGACY_MODEL_PATH = os.path.join(
    HERE, "model_pth_saved", "p_sfo_based.pth"
)
LOSS_MAT_PATH = os.path.join(OUT_DIR, "avglos_sfo_based.mat")
LOSS_CURVE_PATH = os.path.join(OUT_DIR, "loss_curve_sfo_based.png")
CHECKPOINT_ENABLED = True
RESUME_FROM_CHECKPOINT = False
RESUME_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "latest.pth")
SAVE_TRAIN_PREVIEW = True
PREVIEW_EVERY_EPOCHS = 10


def sample_conditions():
    conditions = [
        (wavelength, pitch)
        for wavelength in WAVELENGTH_VALUES_NM
        for pitch in PITCH_VALUES_MM
    ]
    conditions *= TRAIN_SAMPLES_PER_EPOCH // len(conditions)
    conditions += conditions[: TRAIN_SAMPLES_PER_EPOCH % len(conditions)]
    random.shuffle(conditions)
    return conditions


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
        cuda=device.type == "cuda",
    )
    return target_amp.to(device=device, dtype=torch.float32)


class ReconstructionASM:
    """Use the selected ASM backend, matching the comparison protocol."""

    def __init__(self, device):
        self.device = device

    def __call__(self, phase, distance_mm, wavelength_nm, pitch_mm):
        return propagate_phase(
            phase,
            -float(distance_mm),
            float(wavelength_nm),
            float(pitch_mm),
        )


def measure_phase_generation(net, target_intensity, wavelength, distance, pitch):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    phase = net(target_intensity, wavelength, distance, pitch=pitch)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return phase, (time.perf_counter() - start) * 1000.0


def build_model(device):
    return Flex_FourierNet(
        wl=532.0,
        center_distance=CENTER_DISTANCE_MM,
        pitch=PITCH_VALUES_MM[1],
        dim=4,
        init_h=HEIGHT,
        init_w=WIDTH,
    ).to(device)


def save_loss_history(train_losses, valid_losses):
    """Persist the per-epoch losses, as the other v5_5 comparison runs do.

    The .mat holds one value per finished epoch; the .png is re-rendered every
    epoch so a crashed or killed run still has a usable curve. Style matches
    Comparison/{cnh_v3_comparison,ryu_holonet_official_clean}/train.py.
    """
    io.savemat(
        LOSS_MAT_PATH,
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
    ax.set(xlabel="Epoch", ylabel="Loss", title="SFO (original patch) Loss Curve")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(LOSS_CURVE_PATH, dpi=200)
    plt.close(fig)


def _to_float_list(value):
    values = np.asarray(value).squeeze()
    if values.ndim == 0:
        return [float(values)]
    return values.astype(float).tolist()


def load_loss_history(loss_mat_path=LOSS_MAT_PATH):
    if not os.path.exists(loss_mat_path):
        return [], []

    history = io.loadmat(loss_mat_path)
    train_losses = _to_float_list(history.get("avgloss", []))
    valid_losses = _to_float_list(history.get("validloss", []))
    return train_losses, valid_losses


def load_resume_state(net, optimizer, device):
    final_model_path = MODEL_PATH
    if (
        not os.path.exists(final_model_path)
        and not os.path.exists(RESUME_CHECKPOINT_PATH)
        and os.path.exists(LEGACY_MODEL_PATH)
    ):
        final_model_path = LEGACY_MODEL_PATH

    if os.path.exists(final_model_path):
        final_state = torch.load(final_model_path, map_location=device)
        if isinstance(final_state, dict) and "model_state_dict" in final_state:
            net.load_state_dict(final_state["model_state_dict"])
            if "optimizer_state_dict" in final_state:
                optimizer.load_state_dict(final_state["optimizer_state_dict"])
            train_losses = _to_float_list(
                final_state.get("loss_list", final_state.get("train_losses", []))
            )
            valid_losses = _to_float_list(
                final_state.get(
                    "valid_loss_list", final_state.get("valid_losses", [])
                )
            )
            start_epoch = int(final_state.get("epoch", -1)) + 1
        else:
            net.load_state_dict(final_state)
            history_path = LOSS_MAT_PATH
            if not os.path.exists(history_path):
                history_path = os.path.join(
                    HERE, "avglos_sfo_based.mat"
                )
            train_losses, valid_losses = load_loss_history(history_path)
            start_epoch = min(len(train_losses), len(valid_losses))
        print(
            f"Resumed model weights from final pth {final_model_path} "
            f"at epoch {start_epoch}"
        )
        return train_losses, valid_losses, start_epoch

    if os.path.exists(RESUME_CHECKPOINT_PATH):
        checkpoint = torch.load(RESUME_CHECKPOINT_PATH, map_location=device)
        net.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        train_losses = _to_float_list(
            checkpoint.get("loss_list", checkpoint.get("train_losses", []))
        )
        valid_losses = _to_float_list(
            checkpoint.get("valid_loss_list", checkpoint.get("valid_losses", []))
        )
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        print(
            f"Resumed from {RESUME_CHECKPOINT_PATH} "
            f"at epoch {start_epoch}"
        )
        return train_losses, valid_losses, start_epoch

    print("Resume requested, but no final model or checkpoint was found; starting fresh.")
    return [], [], 0


def save_preview_images(phase, reconstruction, epoch, pitch_mm, wavelength_nm, distance_mm):
    """Save one normalized phase and reconstruction preview for an epoch."""
    pitch_um = pitch_mm * 1e3
    wavelength_label = int(round(wavelength_nm))
    distance_label = int(round(distance_mm))
    phase_norm = ((phase.squeeze() + torch.pi) % (2.0 * torch.pi)) / (2.0 * torch.pi)
    cv2.imwrite(
        os.path.join(
            PHASE_DIR,
            f"phase_{OUTPUT_TAG}_epoch{epoch + 1}_p{pitch_um:.2f}_"
            f"{wavelength_label}nm_{distance_label}mm.png",
        ),
        np.uint8(np.clip(phase_norm.detach().cpu().numpy(), 0.0, 1.0) * 255.0),
    )

    recon_amp = reconstruction.squeeze().detach().cpu().numpy()
    recon_intensity = recon_amp * recon_amp
    recon_image = recon_intensity / max(float(recon_intensity.max()), 1.0e-12)
    cv2.imwrite(
        os.path.join(
            RECON_DIR,
            f"recon_{OUTPUT_TAG}_epoch{epoch + 1}_p{pitch_um:.2f}_"
            f"{wavelength_label}nm_{distance_label}mm.png",
        ),
        np.uint8(np.clip(recon_image, 0.0, 1.0) * 255.0),
    )


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("Warning: CUDA is unavailable; full-resolution training will be very slow.")

    net = build_model(device)
    criterion = build_loss(LOSS_MODE, NPCC_WEIGHT, GRADIENT_WEIGHT).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    reconstruction_asm = ReconstructionASM(device)
    print(f"ASM backend: {get_backend()}; batch size: 1")
    print(f"Loss mode: {LOSS_MODE}")

    for directory in (OUT_DIR, CHECKPOINT_DIR, PHASE_DIR, RECON_DIR):
        os.makedirs(directory, exist_ok=True)

    train_losses = []
    valid_losses = []
    start_epoch = 0
    if RESUME_FROM_CHECKPOINT:
        train_losses, valid_losses, start_epoch = load_resume_state(
            net, optimizer, device
        )

    for epoch in trange(start_epoch, NUM_EPOCHS):
        net.train()
        train_sum = 0.0
        phase_time_sum = 0.0
        filter_time_sum = 0.0

        for index, (wavelength_nm, pitch_mm) in enumerate(sample_conditions()):
            optimizer.zero_grad(set_to_none=True)
            distance_mm = random.choice(DISTANCE_VALUES_MM)
            target_amp = load_sample(
                TRAIN_PATH,
                TRAIN_IMAGE_START + index,
                wavelength_nm,
                np.random.randint(0, 100),
                device,
            )
            distance = torch.tensor([[distance_mm]], device=device, dtype=torch.float32)
            wavelength = torch.tensor([[wavelength_nm]], device=device, dtype=torch.float32)
            pitch = torch.tensor([[pitch_mm]], device=device, dtype=torch.float32)

            phase, phase_time_ms = measure_phase_generation(
                net, target_amp.square(), wavelength, distance, pitch
            )
            filter_time_sum += net.phase_generator.distance_encoder.last_filter_time_ms
            phase_time_sum += phase_time_ms
            reconstruction = reconstruction_asm(
                phase, distance_mm, wavelength_nm, pitch_mm
            )
            loss = criterion(reconstruction, target_amp)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at epoch={epoch}, sample={index}, "
                    f"wavelength={wavelength_nm}, pitch={pitch_mm}, distance={distance_mm}"
                )
            loss.backward()
            optimizer.step()
            train_sum += loss.item()

        train_mean = train_sum / TRAIN_SAMPLES_PER_EPOCH
        train_losses.append(train_mean)
        print(
            f"Epoch {epoch + 1}/{NUM_EPOCHS} - Train Loss: {train_mean:.6f} - "
            f"Filter Mapping Time: {filter_time_sum / TRAIN_SAMPLES_PER_EPOCH:.3f} ms - "
            f"Phase Generation Time: {phase_time_sum / TRAIN_SAMPLES_PER_EPOCH:.3f} ms"
        )

        net.eval()
        valid_sum = 0.0
        with torch.no_grad():
            for index in range(VALID_SAMPLES_PER_EPOCH):
                wavelength_nm = random.choice(WAVELENGTH_VALUES_NM)
                pitch_mm = random.choice(PITCH_VALUES_MM)
                distance_mm = random.choice(DISTANCE_VALUES_MM)
                target_amp = load_sample(
                    VALID_PATH,
                    801 + index,
                    wavelength_nm,
                    np.random.randint(0, 100),
                    device,
                )
                distance = torch.tensor([[distance_mm]], device=device, dtype=torch.float32)
                wavelength = torch.tensor([[wavelength_nm]], device=device, dtype=torch.float32)
                pitch = torch.tensor([[pitch_mm]], device=device, dtype=torch.float32)
                phase = net(target_amp.square(), wavelength, distance, pitch=pitch)
                reconstruction = reconstruction_asm(
                    phase, distance_mm, wavelength_nm, pitch_mm
                )
                valid_sum += criterion(reconstruction, target_amp).item()

                if (
                    SAVE_TRAIN_PREVIEW
                    and (epoch + 1) % PREVIEW_EVERY_EPOCHS == 0
                    and index == 38
                ):
                    save_preview_images(
                        phase,
                        reconstruction,
                        epoch,
                        pitch_mm,
                        wavelength_nm,
                        distance_mm,
                    )

        valid_mean = valid_sum / VALID_SAMPLES_PER_EPOCH
        valid_losses.append(valid_mean)
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS} - Valid Loss: {valid_mean:.6f}")
        save_loss_history(train_losses, valid_losses)

        if CHECKPOINT_ENABLED:
            checkpoint_state = {
                "epoch": epoch,
                "model_state_dict": net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss_list": train_losses,
                "valid_loss_list": valid_losses,
                "config": {
                    "OUTPUT_TAG": OUTPUT_TAG,
                    "LEARNING_RATE": LEARNING_RATE,
                    "LOSS_MODE": LOSS_MODE,
                    "NPCC_WEIGHT": NPCC_WEIGHT,
                    "GRADIENT_WEIGHT": GRADIENT_WEIGHT,
                    "ASM_BACKEND": get_backend(),
                },
            }
            torch.save(checkpoint_state, RESUME_CHECKPOINT_PATH)

    torch.save(net.state_dict(), MODEL_PATH)
    save_loss_history(train_losses, valid_losses)
    print(f"Saved model to {MODEL_PATH}")
    print(f"Loss history (.mat) at {LOSS_MAT_PATH}")
    print(f"Loss curve (.png)   at {LOSS_CURVE_PATH}")


if __name__ == "__main__":
    train()
