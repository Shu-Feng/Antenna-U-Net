"""Image loading and output shared by NetB training and evaluation."""

import cv2
import numpy as np
import torch

from config import IMAGE_CHANNEL


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available in this PyTorch installation.")
    return torch.device(name)


def load_amplitude(path, resolution, device, flip=0):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    height, width = resolution
    pixels = cv2.resize(image, (width, height))[..., IMAGE_CHANNEL].astype(np.float32)
    if flip:
        pixels = cv2.flip(pixels, (1, 0, -1)[flip - 1])
    amplitude = torch.from_numpy(pixels).to(device).div_(255).sqrt_()
    return amplitude[None, None]


def save_image(path, image):
    pixels = np.uint8(np.clip(image, 0, 1) * 255)
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f"Could not write image: {path}")


def save_phase(path, phase):
    phase = ((phase[0, 0] + torch.pi) % (2 * torch.pi)) / (2 * torch.pi)
    save_image(path, phase.detach().cpu().numpy())
