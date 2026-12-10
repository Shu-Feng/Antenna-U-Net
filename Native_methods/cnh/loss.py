"""Native CNH reconstruction losses."""

import torch
from torch import nn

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
    """MSE + NPCC + reconstruction-gradient loss."""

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
    """Original CNH objective on a calibrated reconstruction."""

    def __init__(self):
        super().__init__()
        from pytorch_msssim import MS_SSIM

        self.mse = nn.MSELoss()
        self.ms_ssim = MS_SSIM(data_range=1, size_average=True, channel=1)

    def forward(self, reconstruction, target):
        return -0.84 * self.ms_ssim(reconstruction, target) + 0.16 * self.mse(
            reconstruction, target
        )


class HologramLoss(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in ("aligned", "official"):
            raise ValueError(f"Unknown loss mode: {mode!r}")
        self.mode = mode
        self.criterion = ReconstructionLoss() if mode == "aligned" else MSSSIMLoss()

    def forward(self, phase, target, wavelength, z, pitch):
        field = torch.complex(torch.cos(phase), torch.sin(phase))
        reconstruction = torch.abs(propagate_reconstruct(field, z, wavelength, pitch))
        if self.mode == "official":
            reconstruction = torch.sqrt(reconstruction * reconstruction * 0.95 + 1e-12)
            # Use the calibrated amplitude without differentiating through the scale.
            with torch.no_grad():
                scale = target.mean() / reconstruction.mean()
                scaled = reconstruction * scale
            reconstruction = reconstruction - reconstruction.detach() + scaled.detach()
        return self.criterion(reconstruction, target), reconstruction
