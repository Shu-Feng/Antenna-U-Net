

import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from model.FourierNet import Flex_FourierNet
import tools
from propagation import get_backend, propagate_phase


HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_TAG = "sfo_based"
OUT_DIR = os.path.join(HERE, f"out_{OUTPUT_TAG}")
MODEL_PATH = os.path.join(OUT_DIR, "p_sfo_based.pth")
CHECKPOINT_PATH = os.path.join(OUT_DIR, "checkpoints", "latest.pth")
LEGACY_CHECKPOINT_PATH = os.path.join(
    HERE, "checkpoints", "sfo_based", "latest.pth"
)
LEGACY_MODEL_PATH = os.path.join(
    HERE, "model_pth_saved", "p_sfo_based.pth"
)
USE_LATEST_CKPT = False
OUTPUT_DIR = OUT_DIR
PHASE_DIR = os.path.join(OUT_DIR, "phase_maps")
RECON_DIR = os.path.join(OUT_DIR, "recon_maps")
SAVE_PHASE = True
SAVE_RECON = True
IMAGE_PATH = r"D:\data\py\CCNN-CGH-main\DIV2K\DIV2K_train_HR\0805.png"

HEIGHT = 2160
WIDTH = 3840
PITCH_VALUES_MM = (3.60e-3, 3.74e-3)
WAVELENGTH_VALUES_NM = (473.0, 532.0, 660.0)
WAVELENGTH_TO_CHANNEL = {473: 0, 532: 1, 660: 2}
DISTANCE_VALUES_MM = tuple(range(231, 261))
CENTER_DISTANCE_MM = 205.0
CONVERT = False


def psnr(image, target):
    mse = np.mean((image - target) ** 2)
    if mse < 1.0e-10:
        return 100.0
    return 20.0 * np.log10(1.0 / np.sqrt(mse))


def compute_ssim(image, target):
    data_range = max(float(target.max() - target.min()), 1.0e-12)
    return ssim(image, target, data_range=data_range)


def load_target_amplitude(wavelength_nm, device):
    intensity = tools.Loadimage(
        path=IMAGE_PATH,
        channel=WAVELENGTH_TO_CHANNEL[int(round(wavelength_nm))],
        flip=0,
        m=WIDTH,
        n=HEIGHT,
        convert=CONVERT,
    )
    return torch.from_numpy(np.sqrt(intensity)).to(
        device=device,
        dtype=torch.float32,
    ).view(1, 1, HEIGHT, WIDTH)


class ReconstructionASM:
    def __init__(self, device):
        self.device = device

    def __call__(self, phase, distance_mm, wavelength_nm, pitch_mm):
        return propagate_phase(
            phase,
            -float(distance_mm),
            float(wavelength_nm),
            float(pitch_mm),
        )


def load_model(device):
    net = Flex_FourierNet(
        wl=532.0,
        center_distance=CENTER_DISTANCE_MM,
        pitch=PITCH_VALUES_MM[1],
        dim=4,
        init_h=HEIGHT,
        init_w=WIDTH,
    ).to(device)
    if USE_LATEST_CKPT:
        weight_candidates = (
            CHECKPOINT_PATH,
            LEGACY_CHECKPOINT_PATH,
            MODEL_PATH,
            LEGACY_MODEL_PATH,
        )
    else:
        weight_candidates = (MODEL_PATH, LEGACY_MODEL_PATH)
    weights_path = next(
        (candidate for candidate in weight_candidates if os.path.exists(candidate)),
        None,
    )
    if weights_path is None:
        raise FileNotFoundError(
            "No model/checkpoint found. Checked:\n" + "\n".join(weight_candidates)
        )
    print(f"Loading weights from {weights_path}")
    state = torch.load(weights_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    net.load_state_dict(state)
    return net.eval()


def evaluate():
    if not torch.cuda.is_available():
        raise RuntimeError("Full-resolution original-ASM evaluation requires CUDA.")
    device = torch.device("cuda")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PHASE_DIR, exist_ok=True)
    os.makedirs(RECON_DIR, exist_ok=True)
    net = load_model(device)
    reconstruction_asm = ReconstructionASM(device)
    print(f"ASM backend: {get_backend()}; batch size: 1")

    with open(
        os.path.join(OUTPUT_DIR, "phase_generation_times_sfo_based.txt"),
        "w",
        encoding="utf-8",
    ) as time_file:
        time_file.write(
            f"ASM backend: {get_backend()}; phase time excludes reconstruction ASM.\n"
        )
        for pitch_mm in PITCH_VALUES_MM:
            for wavelength_nm in WAVELENGTH_VALUES_NM:
                target_amp = load_target_amplitude(wavelength_nm, device)
                target_np = target_amp.squeeze().cpu().numpy()
                target_intensity = target_amp.square()
                wavelength_label = int(round(wavelength_nm))
                cv2.imwrite(
                    os.path.join(
                        OUT_DIR,
                        f"target_{OUTPUT_TAG}_{wavelength_label}nm.png",
                    ),
                    np.uint8(
                        np.clip(target_np * target_np, 0.0, 1.0) * 255.0
                    ),
                )
                phase_times = []
                psnr_values = []
                ssim_values = []
                pitch_um = pitch_mm * 1e3

                for distance_mm in tqdm(
                    DISTANCE_VALUES_MM,
                    desc=f"{pitch_um:.2f}um/{wavelength_nm:.0f}nm",
                ):
                    distance = torch.tensor(
                        [[distance_mm]], device=device, dtype=torch.float32
                    )
                    wavelength = torch.tensor(
                        [[wavelength_nm]], device=device, dtype=torch.float32
                    )
                    pitch = torch.tensor(
                        [[pitch_mm]], device=device, dtype=torch.float32
                    )
                    with torch.no_grad():
                        torch.cuda.synchronize(device)
                        start = time.perf_counter()
                        phase = net(
                            target_intensity,
                            wavelength,
                            distance,
                            pitch=pitch,
                        )
                        torch.cuda.synchronize(device)
                        phase_time_ms = (time.perf_counter() - start) * 1000.0
                        reconstruction = reconstruction_asm(
                            phase, distance_mm, wavelength_nm, pitch_mm
                        )

                    phase_times.append(phase_time_ms)
                    reconstruction_np = reconstruction.squeeze().cpu().numpy()
                    pitch_um_label = f"{pitch_um:.2f}"
                    phase_norm = (
                        (phase.squeeze() + torch.pi) % (2.0 * torch.pi)
                    ) / (2.0 * torch.pi)
                    if SAVE_PHASE:
                        cv2.imwrite(
                            os.path.join(
                                PHASE_DIR,
                                f"phase_{OUTPUT_TAG}_p{pitch_um_label}_"
                                f"{wavelength_label}nm_{int(distance_mm)}mm.png",
                            ),
                            np.uint8(
                                np.clip(phase_norm.cpu().numpy(), 0.0, 1.0) * 255.0
                            ),
                        )
                    recon_intensity = reconstruction_np * reconstruction_np
                    recon_image = recon_intensity / max(
                        float(recon_intensity.max()), 1.0e-12
                    )
                    if SAVE_RECON:
                        cv2.imwrite(
                            os.path.join(
                                RECON_DIR,
                                f"recon_{OUTPUT_TAG}_p{pitch_um_label}_"
                                f"{wavelength_label}nm_{int(distance_mm)}mm.png",
                            ),
                            np.uint8(np.clip(recon_image, 0.0, 1.0) * 255.0),
                        )
                    psnr_value = psnr(reconstruction_np, target_np)
                    ssim_value = compute_ssim(reconstruction_np, target_np)
                    psnr_values.append(psnr_value)
                    ssim_values.append(ssim_value)

                    label = (
                        f"pitch={pitch_um:.2f}um, wavelength={wavelength_nm:.0f}nm, "
                        f"z={distance_mm}mm"
                    )
                    time_file.write(
                        f"{label}: phase generation={phase_time_ms:.3f} ms; "
                        f"filter mapping="
                        f"{net.phase_generator.distance_encoder.last_filter_time_ms:.3f} ms\n"
                    )

                usable = phase_times[1:] if len(phase_times) > 1 else phase_times
                time_file.write(
                    f"Average excluding first warm-up, {pitch_um:.2f}um/"
                    f"{wavelength_nm:.0f}nm: "
                    f"{sum(usable) / max(len(usable), 1):.3f} ms\n"
                )
                np.savetxt(
                    os.path.join(
                        OUTPUT_DIR,
                        f"psnr_p{pitch_um:.2f}um_{wavelength_nm:.0f}nm.txt",
                    ),
                    np.asarray(psnr_values),
                )
                np.savetxt(
                    os.path.join(
                        OUTPUT_DIR,
                        f"ssim_p{pitch_um:.2f}um_{wavelength_nm:.0f}nm.txt",
                    ),
                    np.asarray(ssim_values),
                )


if __name__ == "__main__":
    evaluate()
