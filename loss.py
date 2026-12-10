import torch
from torch import nn

from ASM import ASM_Band_limit


class NPCC(nn.Module):
    """Normalized Pearson correlation loss."""

    def forward(self, image, target):
        batch, channels = image.shape[:2]
        image = image.reshape(batch, channels, -1)
        target = target.reshape(batch, channels, -1)
        image = image - image.mean(dim=2, keepdim=True)
        target = target - target.mean(dim=2, keepdim=True)
        covariance = (image * target).sum(dim=2)
        image_var = image.square().sum(dim=2)
        target_var = target.square().sum(dim=2)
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
    """MSE + NPCC + reconstruction-gradient loss.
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


class HologramLoss(nn.Module):
    """Phase -> ASM reconstruction -> reconstruction loss.
    """

    def __init__(self, npcc_weight=0.1, gradient_weight=0.05):
        super().__init__()
        self.criterion = ReconstructionLoss(npcc_weight, gradient_weight)

    def forward(self, phase_map, target_amp, wavelength, z_value, pitch_value):
        slm_complex = torch.complex(torch.cos(phase_map), torch.sin(phase_map))
        recon_complex = ASM_Band_limit(
            uin=slm_complex,
            z=-z_value,
            lamda=wavelength,
            pitch=pitch_value,
            bandlimit="limit",
            cut="cut",
        )
        recon_amp = torch.abs(recon_complex)
        return self.criterion(recon_amp, target_amp), recon_amp
