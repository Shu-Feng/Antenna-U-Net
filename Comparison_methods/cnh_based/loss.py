"""
CNH v3 training losses.
"""
import torch
from torch import nn
from pytorch_msssim import MS_SSIM

from propagation_ASM import propagate_reconstruct


class NPCC(nn.Module):
    """Normalized Pearson correlation loss."""

    def forward(self, image, target):
        batch, channels = image.shape[:2]
        image = image.reshape(batch, channels, -1)
        target = target.reshape(batch, channels, -1)
        image = image - image.mean(dim=2, keepdim=True)
        target = target - target.mean(dim=2, keepdim=True)
        covariance = (image * target).sum(dim=2)
        image_var = (image.square()).sum(dim=2)
        target_var = (target.square()).sum(dim=2)
        pearson = covariance / torch.sqrt(image_var * target_var + 1e-8)
        return 1.0 - pearson.mean()


def reconstruction_gradient_loss(image, target):
    image_dx = image[..., :, 1:] - image[..., :, :-1]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    image_dy = image[..., 1:, :] - image[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    return (
        torch.abs(image_dx - target_dx).mean()
        + torch.abs(image_dy - target_dy).mean()
    )


class ReconstructionLoss(nn.Module):
    """
    MSE + NPCC + reconstruction gradient (aligned protocol).
    """

    def __init__(self, npcc_weight=0.1, gradient_weight=0.05):
        super().__init__()
        self.mse = nn.MSELoss()
        self.npcc = NPCC()
        self.npcc_weight = npcc_weight
        self.gradient_weight = gradient_weight

    def forward(self, reconstruction, target):
        mse = self.mse(reconstruction, target)
        npcc = self.npcc(reconstruction, target)
        gradient = reconstruction_gradient_loss(reconstruction, target)
        return mse + self.npcc_weight * npcc + self.gradient_weight * gradient


class MSSSIMLoss(nn.Module):
    """
    Official CNH loss: -0.84*MS-SSIM + 0.16*MSE.
    """

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.ms_ssim = MS_SSIM(data_range=1, size_average=True, channel=1)

    def forward(self, reconstruction, target):
        return (
            -0.84 * self.ms_ssim(reconstruction, target)
            + 0.16 * self.mse(reconstruction, target)
        )


def build_loss(mode="aligned"):
    """
    Build the loss for the given mode.
    """
    if mode == "aligned":
        return ReconstructionLoss()
    if mode == "official":
        return MSSSIMLoss()
    raise ValueError(f"unknown LOSS_MODE: {mode!r}; choose 'aligned' | 'official'")


class HologramLoss(nn.Module):
    """
    Phase -> propagation -> loss; official mode applies the official amplitude calibration.
    """

    def __init__(self, criterion, official=False):
        super().__init__()
        self.criterion = criterion
        self.official = official

    def forward(self, holo_phase, target_amp, wavelength, z_value, pitch_value):
        slm_complex = torch.complex(torch.cos(holo_phase), torch.sin(holo_phase))
        recon_complex = propagate_reconstruct(
            slm_complex,
            z_value,
            wavelength,
            pitch_value,
        )
        recon_amp = torch.abs(recon_complex)

        if self.official:
            # official: 0.95 intensity scaling, then global mean calibration
            recon_amp = torch.sqrt(recon_amp * recon_amp * 0.95 + 1e-12)
            with torch.no_grad():
                scale = target_amp.mean() / recon_amp.mean()
                scaled = recon_amp * scale
            recon_amp = recon_amp - recon_amp.detach() + scaled.detach()

        return self.criterion(recon_amp, target_amp), recon_amp
