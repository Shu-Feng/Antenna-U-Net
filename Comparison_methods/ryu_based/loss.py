"""
Ryu HoloNet training losses (aligned / official).
"""
import torch
from torch import nn

from propagation import propagate_reconstruct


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
    """
    MSE + NPCC + reconstruction-gradient loss.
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


_VGG16_FEATURE_LAYERS = {
    "relu1_2": 3,
    "relu2_2": 8,
    "relu3_3": 15,
    "relu4_3": 22,
}
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class VGGPerceptualLoss(nn.Module):
    """
    Multi-layer L1 feature distance on ImageNet-pretrained VGG16.
    """

    def __init__(
        self,
        layer_names=("relu1_2", "relu2_2", "relu3_3", "relu4_3"),
        layer_weights=None,
    ):
        super().__init__()
        try:
            from torchvision import models
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                'LOSS_MODE="official" requires torchvision (VGG16 perceptual loss).'
                "pip install torchvision, or set LOSS_MODE='aligned'."
            ) from exc

        for name in layer_names:
            if name not in _VGG16_FEATURE_LAYERS:
                raise ValueError(f"unsupported VGG16 layer: {name!r}")

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        features = vgg.features
        self.slices = nn.ModuleList()
        self.layer_names = list(layer_names)
        start = 0
        for name in self.layer_names:
            end = _VGG16_FEATURE_LAYERS[name] + 1
            self.slices.append(nn.Sequential(*list(features[start:end])))
            start = end
        for parameter in self.parameters():
            parameter.requires_grad = False

        if layer_weights is None:
            layer_weights = [1.0] * len(self.layer_names)
        if len(layer_weights) != len(self.layer_names):
            raise ValueError("layer_weights length must match layer_names")
        self.register_buffer(
            "layer_weights",
            torch.tensor(layer_weights, dtype=torch.float32),
        )

        mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def _to_vgg_input(self, x):
        """
        Single/multi-channel input -> ImageNet-normalized 3 channels.
        """
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.size(1) == 2:
            x = torch.cat([x, torch.zeros_like(x[:, :1])], dim=1)
        elif x.size(1) > 3:
            x = x[:, :3]
        return (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)

    def forward(self, image, target):
        x = self._to_vgg_input(image.to(dtype=torch.float32))
        y = self._to_vgg_input(target.to(dtype=torch.float32))
        total = image.new_zeros(())
        for slice_module, weight in zip(self.slices, self.layer_weights):
            x = slice_module(x)
            y = slice_module(y)
            total = total + weight * torch.nn.functional.l1_loss(x, y)
        return total / self.layer_weights.sum()


class PaperStyleLoss(nn.Module):
    """
    MSE + 0.25 x VGG perceptual loss (paper setting).
    """

    def __init__(
        self,
        perceptual_weight=0.25,
        layer_names=("relu1_2", "relu2_2", "relu3_3", "relu4_3"),
    ):
        super().__init__()
        self.mse = nn.MSELoss()
        self.perceptual = VGGPerceptualLoss(layer_names=layer_names)
        self.perceptual_weight = perceptual_weight

    def forward(self, reconstruction, target):
        mse = self.mse(reconstruction, target)
        perceptual = self.perceptual(reconstruction, target)
        return mse + self.perceptual_weight * perceptual


def build_loss(mode):
    """
    Build the loss for the given mode.
    """
    if mode == "aligned":
        return ReconstructionLoss()
    if mode == "official":
        return PaperStyleLoss()
    raise ValueError(f"unknown LOSS_MODE: {mode!r}; choose 'aligned' | 'official'")


def loss_description(mode):
    if mode == "aligned":
        return (
            "MSE + 0.1 x NPCC + 0.05 x gradient  "
            " (= aligned loss used in the main table)"
        )
    if mode == "official":
        return (
            "MSE + 0.25 x VGG16 perceptual loss  "
            " (= paper setting; layer set {relu1_2,2_2,3_3,4_3} is our choice)"
        )
    return f"unknown LOSS_MODE: {mode!r}"


class HologramLoss(nn.Module):
    """
    Phase -> propagation reconstruction -> loss.
    """

    def __init__(self, criterion, backend="asm"):
        super().__init__()
        self.criterion = criterion
        self.backend = backend

    def forward(self, phase_map, target_amp, wavelength, z_value, pitch_value):
        slm_complex = torch.complex(torch.cos(phase_map), torch.sin(phase_map))
        recon_complex = propagate_reconstruct(
            slm_complex,
            z=z_value,
            wavelength=wavelength,
            pitch=pitch_value,
            backend=self.backend,
        )
        recon_amp = torch.abs(recon_complex)
        return self.criterion(recon_amp, target_amp), recon_amp
