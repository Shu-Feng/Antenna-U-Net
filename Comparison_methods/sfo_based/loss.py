import torch
from torch import nn

try:
    import lpips
except Exception:
    lpips = None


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


class TV(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        h_tv = x[:, :, 1:, :] - x[:, :, :-1, :]
        w_tv = x[:, :, :, 1:] - x[:, :, :, :-1]
        return h_tv, w_tv


class Merge1(nn.Module):
    def __init__(self, percep_weight):
        super().__init__()
        self.mse = nn.MSELoss()
        self.weight = percep_weight
        self.percep = lpips.LPIPS(net='vgg').cuda() if lpips is not None else None

    def forward(self, x, y):
        if self.percep is None:
            return self.mse(x, y)
        return self.mse(x, y) + self.weight * torch.mean(self.percep(x, y))


class Merge2(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.npcc = NPCC()

    def forward(self, x, y):
        return 2 * self.mse(x, y) + self.npcc(x, y)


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
    MSE + 0.1*NPCC + 0.05*gradient (aligned protocol).
    """

    def __init__(self, npcc_weight=0.1, gradient_weight=0.05):
        super().__init__()
        self.mse = nn.MSELoss()
        self.npcc = NPCC()
        self.npcc_weight = npcc_weight
        self.gradient_weight = gradient_weight

    def forward(self, reconstruction, target):
        return (
            self.mse(reconstruction, target)
            + self.npcc_weight * self.npcc(reconstruction, target)
            + self.gradient_weight * reconstruction_gradient_loss(reconstruction, target)
        )


def build_loss(mode="aligned", npcc_weight=0.1, gradient_weight=0.05):
    """
    Build the loss for the given mode.
    """
    if mode == "aligned":
        return ReconstructionLoss(npcc_weight, gradient_weight)
    if mode == "official":
        return Merge2()
    raise ValueError(f"unknown LOSS_MODE: {mode!r}; choose 'aligned' | 'official'")
