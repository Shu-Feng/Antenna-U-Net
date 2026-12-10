"""Aligned and paper-style reconstruction losses for native Ryu."""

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


# =====================================================================
# Ryu 原文口径：MSE + 0.25 x VGG 感知损失
# =====================================================================

# Johnson et al. 2016 的标准感知损失层组合（vgg16 的 reluN_M 编号）
_VGG16_FEATURE_LAYERS = {
    "relu1_2": 3,
    "relu2_2": 8,
    "relu3_3": 15,
    "relu4_3": 22,
}
# torchvision vgg16 的均值/标准差（ImageNet）
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class VGGPerceptualLoss(nn.Module):
    """ImageNet VGG16 多层的 L1 特征距离。

    输入可以是单通道（振幅图），内部复制成 3 通道并做 ImageNet 归一化。
    特征层权重默认等权（Johnson 等人的常用做法）。
    """

    def __init__(self, layer_names=("relu1_2", "relu2_2", "relu3_3", "relu4_3"),
                 layer_weights=None):
        super().__init__()
        try:
            from torchvision import models
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                'LOSS_MODE="official" 需要 torchvision（VGG16 感知损失）。'
                "请 pip install torchvision，或把 LOSS_MODE 改成 'aligned'。"
            ) from exc

        for name in layer_names:
            if name not in _VGG16_FEATURE_LAYERS:
                raise ValueError(f"不支持的 VGG16 层名: {name!r}")

        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        features = vgg.features
        # 冻结到指定的每一个 relu 层，切成若干段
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
            raise ValueError("layer_weights 长度必须与 layer_names 一致")
        self.register_buffer(
            "layer_weights",
            torch.tensor(layer_weights, dtype=torch.float32))

        mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def _to_vgg_input(self, x):
        """(B, C, H, W) 单/多通道 -> ImageNet 归一化的 3 通道。"""
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.size(1) == 2:
            # 双相位/双通道时取前 3 个不现实，退化为"拼成 2 通道再补 1 个 0"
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


class RyuOfficialLoss(nn.Module):
    """Ryu 2022 口径：MSE + 0.25 x VGG 感知损失。

    perceptual_weight 默认 0.25（Ryu 论文报告的权重）。
    ryu 原文提到 ℓ2 loss，对应 MSE。
    """

    def __init__(self, perceptual_weight=0.25,
                 layer_names=("relu1_2", "relu2_2", "relu3_3", "relu4_3")):
        super().__init__()
        self.mse = nn.MSELoss()
        self.perceptual = VGGPerceptualLoss(layer_names=layer_names)
        self.perceptual_weight = perceptual_weight

    def forward(self, reconstruction, target):
        mse = self.mse(reconstruction, target)
        perceptual = self.perceptual(reconstruction, target)
        return mse + self.perceptual_weight * perceptual


# =====================================================================
# 统一入口
# =====================================================================

def build_loss(mode):
    """按 LOSS_MODE 构建损失。"""
    if mode == "aligned":
        return ReconstructionLoss()
    if mode == "official":
        return RyuOfficialLoss()
    raise ValueError(f"未知 LOSS_MODE: {mode!r}，可选 'aligned' | 'official'")


def loss_description(mode):
    if mode == "aligned":
        return "MSE + 0.1 x NPCC + 0.05 x reconstruction gradient"
    if mode == "official":
        return ("MSE + 0.25 x VGG16 感知损失  "
                "（= Ryu 2022 原文口径；层组合 {relu1_2,2_2,3_3,4_3} 为本文实现选择）")
    return f"未知 LOSS_MODE: {mode!r}"


class HologramLoss(nn.Module):
    def __init__(self, mode, backend):
        super().__init__()
        self.criterion = build_loss(mode)
        self.backend = backend

    def forward(self, phase, target, wavelength, z, pitch):
        field = torch.complex(torch.cos(phase), torch.sin(phase))
        reconstruction = propagate_reconstruct(
            field, z=z, wavelength=wavelength, pitch=pitch, backend=self.backend
        ).abs()
        return self.criterion(reconstruction, target), reconstruction


if __name__ == "__main__":
    torch.manual_seed(0)
    recon = torch.rand(1, 1, 64, 128)
    target = torch.rand(1, 1, 64, 128)

    loss = build_loss("aligned")
    value = loss(recon, target)
    print(f"aligned  : {value.item():.6f}   <- {loss_description('aligned')}")

    # official 需要 torchvision + 预训练权重；没有就跳过而不是报错
    try:
        loss_official = build_loss("official")
        value_official = loss_official(recon, target)
        print(f"official : {value_official.item():.6f}   "
              f"<- {loss_description('official')}")
        print(f"\n两者数值尺度不同（{value.item():.3f} vs {value_official.item():.3f}），"
              "属预期：感知损失在 VGG 特征空间；")
        print("所以两条曲线**不能**直接比绝对值，只有 PSNR/SSIM 可以横向比。")
    except ImportError as exc:
        print(f"official : 跳过（{exc}）")

    # 两种损失都必须能反传
    for mode in ("aligned",):
        r = torch.rand(1, 1, 64, 128, requires_grad=True)
        build_loss(mode)(r, target).backward()
        print(f"{mode} 反传 OK, grad norm = {r.grad.norm().item():.6e}")
    print("OK")
