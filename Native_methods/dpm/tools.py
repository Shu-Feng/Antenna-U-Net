"""Image loading, metrics, and output helpers for DPM evaluation."""

import cv2
import numpy as np
import torch
from skimage.metrics import structural_similarity as ski_ssim


def load_target_amplitude(path, channel, width, height, convert, device):
    """Load one BGR channel as a (1, 1, H, W) amplitude tensor."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    image = cv2.resize(image, (width, height))[..., channel] / 255.0
    if convert:
        image = np.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055) ** (12 / 5))
    intensity = torch.from_numpy(image).to(device=device, dtype=torch.float32)
    return torch.sqrt(torch.clamp(intensity, min=0.0)).view(1, 1, height, width)


def psnr(img1, img2):
    """Amplitude-domain PSNR (identical to v11 scripts)."""
    mse = np.mean((img1 - img2) ** 2)
    if mse < 1.0e-10:
        return 100.0
    return 20.0 * np.log10(1.0 / np.sqrt(mse))


def compute_ssim(img1, img2):
    """Amplitude-domain SSIM matched to v11 scripts."""
    data_range = float(img1.max() - img1.min()) or 1.0
    return ski_ssim(img1, img2, data_range=data_range)


def save_phase_image(phase, path):
    """Save a phase map as an 8-bit PNG, wrapped to [0, 2pi] -> [0, 255]."""
    phase_np = phase.squeeze().cpu().numpy()
    phase_norm = ((phase_np + np.pi) % (2.0 * np.pi)) / (2.0 * np.pi)
    cv2.imwrite(str(path), np.uint8(phase_norm * 255.0))


def save_recon_image(recon_amp, path):
    """
    Save a reconstructed intensity image normalised to [0, 255].

    Matches the v11 convention: intensity = amplitude**2, then normalise by
    the maximum intensity of this reconstruction.
    """
    recon_amp = recon_amp.squeeze().cpu().numpy()
    recon_intensity = recon_amp * recon_amp
    recon_image = recon_intensity / max(recon_intensity.max(), 1e-12)
    cv2.imwrite(str(path), np.uint8(recon_image * 255.0))


def write_metric_line(file_obj, pitch, wavelength_nm, z_mm, value, metric_name):
    file_obj.write(
        f"pitch={pitch * 1e6:.2f}um, {wavelength_nm}nm, {z_mm:.2f}mm: "
        f"{metric_name} = {value:.4f}\n"
    )
