"""Energy-calibrated reconstruction objective for the native SFO baseline."""

import torch
from torch import nn

NPCC_WEIGHT = 0.1
GRADIENT_WEIGHT = 0.05


class NPCC(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, image, target):
        batch, channel, _, _ = image.shape
        x = image.contiguous().view(batch, channel, -1)
        target = target.contiguous().view(batch, channel, -1)

        mean1 = torch.mean(x, dim=2, keepdim=True)
        mean2 = torch.mean(target, dim=2, keepdim=True)

        x_centered = x - mean1
        target_centered = target - mean2

        cov = torch.sum(x_centered * target_centered, dim=2)
        var_x = torch.sum(x_centered ** 2, dim=2)
        var_y = torch.sum(target_centered ** 2, dim=2)

        pearson = cov / torch.sqrt(var_x * var_y + 1e-8)
        return 1 - pearson.mean()


def energy_calibrate(reconstruction, target):
    """Match intensity sums per sample without detaching the scale."""
    target_energy = torch.sum(target.square(), dim=(-2, -1), keepdim=True)
    recon_energy = torch.sum(reconstruction.square(), dim=(-2, -1), keepdim=True)
    return reconstruction * torch.sqrt(
        target_energy / torch.clamp(recon_energy, min=1.0e-12)
    )


def reconstruction_gradient_loss(image, target):
    image_dx = image[..., :, 1:] - image[..., :, :-1]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    image_dy = image[..., 1:, :] - image[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    return torch.abs(image_dx - target_dx).mean() + torch.abs(image_dy - target_dy).mean()


class ReconstructionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.npcc = NPCC()

    def forward(self, reconstruction, target):
        reconstruction = energy_calibrate(reconstruction, target)
        loss = (
            self.mse(reconstruction, target)
            + NPCC_WEIGHT * self.npcc(reconstruction, target)
            + GRADIENT_WEIGHT * reconstruction_gradient_loss(reconstruction, target)
        )
        return loss, reconstruction

