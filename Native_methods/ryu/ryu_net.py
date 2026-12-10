r"""
Ryu 2022 baseline 的组装层 —— HoloNet 的 U-Net 结构 + Ryu 的参数补丁。

==============================================================================
命名为什么长这样
==============================================================================
HoloNet 官方 `holonet.py` 里的单路变体叫 `PhaseOnlyUnet`：

    class PhaseOnlyUnet(nn.Module):
        def __init__(self, num_down=10, num_features_init=16, norm=nn.BatchNorm2d):
            net = [Unet(1, 1, num_features_init, num_down, 1024, use_dropout=False,
                        upsampling_mode='transpose', norm=norm, outermost_linear=True),
                   nn.Hardtanh(-math.pi, math.pi)]
            self.net = nn.Sequential(*net)

本类 = 那个 `PhaseOnlyUnet` + Ryu 的参数补丁，所以沿用它的命名法：
    `DepthEmbeddedPhaseOnlyUnet`
参数名也对齐 HoloNet（`num_features_init` / `max_features` / `upsampling_mode` /
`outermost_linear` / `norm`），旧名 `nf0` / `max_channels` 仍然接受。

==============================================================================
两种骨架 style
==============================================================================
  unet_style="patched"   ★ 默认
       直接构造 HoloNet 官方的 `Unet` 类（**一行不改**），补丁挂
       `forward_pre_hook`。→ "we use HoloNet's Unet class unmodified."
  unet_style="unfolded"
       展开成显式 encoder/decoder。旧版（2026-09 之前）训练权重用的是这套键名。
       两者逐位等价（holonet_unet.py 自检 + check_equivalence.py 第 [1] 节）。

换 style 会让 state_dict 键名变化，用 `adapt_legacy_state_dict()` 无损转换即可。
"""

import math
import os

import torch
import torch.nn as nn

from depth_embedding import DepthEmbeddingBlock, ScalarNormalizer
from holonet_unet import (
    build_holonet_unet,
    count_parameters,
    convert_unfolded_to_nested,
)


# =====================================================================
# 参数范围（与 v11 训练分布一致：z 180-230 mm、λ 473/532/660 nm、pitch 3.6/3.74 µm）
# =====================================================================

DEFAULT_DISTANCE_RANGE = (180e-3, 230e-3)
DEFAULT_WAVELENGTH_RANGE = (532e-9, 532e-9)
DEFAULT_PITCH_RANGE = (3.6e-6, 3.6e-6)


class DepthEmbeddedPhaseOnlyUnet(nn.Module):
    """HoloNet 单路 U-Net（`PhaseOnlyUnet` 结构）+ Ryu 式参数补丁。

    前向签名与 model_11_v2_no_residual_no_mask.MainNet 一致，
    因此训练 / 评估脚本只需替换 import 与构造语句。

    unet_style
        "patched"   官方 `Unet` 类原样 + 瓶颈 pre-hook 补丁（默认）
        "unfolded"  展开版（旧版权重键名；支持 down_stride != 2）
    unet_backend
        "official"  用官方仓库 utils 里的类（默认）
        "local"     用 holonet_unet.py 里的逐行复刻（无官方仓库时）
    fuse_mode
        "sum"       三路 embedding 直接相加（**Ryu 原文形式**，主表用这个）
        "concat"    三路拼接后 1x1 卷积融合（能表达 z-lambda 耦合，作为补强对照）
    """

    def __init__(self, in_channels=1, out_channels=1,
                 num_features_init=8, num_down=4, max_features=128,
                 nf0=None, max_channels=None,
                 use_dropout=False, dropout_prob=0.1,
                 upsampling_mode="transpose", norm=nn.BatchNorm2d,
                 outermost_linear=True, down_stride=2, center_norm=None,
                 output_activation="hardtanh",
                 distance_range=DEFAULT_DISTANCE_RANGE,
                 wavelength_range=DEFAULT_WAVELENGTH_RANGE,
                 pitch_range=DEFAULT_PITCH_RANGE,
                 embed_hidden=256, embed_layers=3, fuse_mode="sum",
                 pad_to_divisible=True,
                 unet_style="patched", unet_backend="official"):
        super().__init__()

        # 旧名兼容
        if nf0 is not None:
            num_features_init = nf0
        if max_channels is not None:
            max_features = max_channels

        if unet_style != "patched":
            raise ValueError(
                "本版本只保留 HoloNet 官方嵌套 Unet + patched 瓶颈补丁路径；"
                "unfolded 兼容路径已停用。")
        if unet_backend != "official":
            raise ValueError(
                "本版本只使用本目录内置的 HoloNet official U-Net backend。")
        # 官方 DownBlock/UpBlock 把 stride=2 写死。
        if down_stride != 2:
            raise ValueError(
                "HoloNet 官方 DownBlock/UpBlock 固定使用 stride=2。")

        self.unet_style = unet_style
        self.unet_backend = unet_backend
        self.num_down = num_down
        self.num_features_init = num_features_init
        self.max_features = max_features
        self.down_stride = down_stride

        backbone_kwargs = dict(
            in_channels=in_channels, out_channels=out_channels,
            num_features_init=num_features_init, num_down=num_down,
            max_features=max_features, use_dropout=use_dropout,
            dropout_prob=dropout_prob, upsampling_mode=upsampling_mode,
            norm=norm, outermost_linear=outermost_linear,
        )
        if down_stride != 2:
            raise ValueError("HoloNet 官方 DownBlock/UpBlock 固定使用 stride=2。")

        self.unet = build_holonet_unet(style=unet_style,
                                       backend=unet_backend,
                                       **backbone_kwargs)

        self.bottleneck_channels = self.unet.center_channels
        self.fuse_mode = fuse_mode
        self.pad_to_divisible = pad_to_divisible
        self.divisible_by = down_stride ** num_down

        self.norm_distance = ScalarNormalizer(*distance_range)
        self.norm_wavelength = None
        self.norm_pitch = None

        # Ryu 是「一个标量 -> 一个 embedding block」；三个参数即三个 block
        self.embed_distance = DepthEmbeddingBlock(
            self.bottleneck_channels, embed_hidden, embed_layers)
        # Wavelength and pixel pitch are fixed optical constants, not network inputs.

        if fuse_mode != "sum":
            raise ValueError("The depth-only model supports fuse_mode='sum' only")
        self.fusion = None

        if output_activation == "hardtanh":
            self.output_activation = nn.Hardtanh(-math.pi, math.pi)
        elif output_activation == "tanh":
            self.output_activation = nn.Tanh()
        elif output_activation in (None, "none"):
            self.output_activation = nn.Identity()
        else:
            raise ValueError(f"Unknown output_activation: {output_activation}")

    # ---------------- 参数注入 ----------------

    def compute_parameter_bias(self, z, wavelength=None, pitch_tensor=None):
        """三个参数 -> 一个 (B, C, 1, 1) 的瓶颈偏置（这就是「补丁」）。"""
        return self.embed_distance(self.norm_distance(z))

    # ---------------- 前向 ----------------

    def forward(self, x, wavelength=None, z=None, pitch=None, return_aux=False):
        # 与 v11 相同的入参形式：x 可以是复数张量（取模得到振幅）
        if x.dim() == 5:
            x = x.view(x.size(0), -1, x.size(-2), x.size(-1))
        if torch.is_complex(x):
            x = x.abs()
        amplitude = x.to(dtype=torch.float32)
        batch = amplitude.shape[0]

        if z is None:
            z = wavelength
        if not isinstance(z, torch.Tensor):
            z = torch.tensor([z] * batch, dtype=torch.float32, device=x.device)
        if torch.is_tensor(z):
            z = z.reshape(-1).to(dtype=torch.float32, device=x.device)
            if z.numel() == 1 and batch > 1:
                z = z.expand(batch)
            if z.numel() != batch:
                raise ValueError(f"Expected one distance per batch item ({batch}), got {z.numel()}")
        else:
            z = torch.full((batch,), float(z), dtype=torch.float32, device=x.device)
        bias = self.compute_parameter_bias(z)

        target_shape = amplitude.shape[-2:]
        if self.pad_to_divisible:
            amplitude, pad_offsets = self._pad_to_divisible(amplitude)
        else:
            pad_offsets = None

        # 补丁在这一行进入网络：两种 style 的签名一致
        out = self.unet(amplitude, parameter_bias=bias)

        if pad_offsets is not None:
            out = self._crop_padded(out, target_shape, pad_offsets)

        phase = self.output_activation(out)

        if return_aux:
            # 本网络没有深监督分支；为保持与 v11 相同的调用签名，aux 复用主输出。
            return phase, phase
        return phase

    # ---------------- padding 辅助 ----------------

    def _pad_to_divisible(self, x):
        """向上取整到 2^k 的倍数，使每一级的空间尺寸都是偶数。

        ⚠️ 为什么不能只判"能否被 2^k 整除"
            2160 能被 16 整除（2160 = 16 x 135），但 135 是**奇数**！
            官方 UpBlock 用的是 ConvTranspose2d(k=4, s=2, p=1)，输出恰好是输入 2 倍；
            而 UnetSkipConnectionBlock.forward 里
                res = torch.cat([x, forward_passed], 1)
            要求 x 与 forward_passed 空间尺寸一致。x 是 270（level 2 输出），
            forward_passed 是 135 上采样回来的 270 —— 但若在某级遇到奇数，
            2*135 = 270 与 135 的"上一级"对不上，就会报
                Sizes of tensors must match except in dimension 1.
            实测 (1,1,2160,3840) 在官方 Unet 上直接抛错。

            所以这里的判据必须是「**每一级**都是偶数」：
                height % 2 == 0, height/2 % 2 == 0, ..., height/2^(k-1) % 2 == 0
            等价于 height 能被 2^k 整除，且 height/2^(k-1) 是偶数
            —— 更简单可靠的做法是直接补到 2^(k+1) 的倍数：
                2160 -> 4096？ 太大。用 2^(k+1) = 32：2160 -> 2176（+16），
                2176/16 = 136（偶数）✓，各中间级 1088/544/272/136 全偶 ✓
        """
        multiple = self.divisible_by
        height, width = x.shape[-2:]
        pad_h = (multiple - height % multiple) % multiple
        pad_w = (multiple - width % multiple) % multiple
        # 关键补丁：若补完后最深层尺寸仍是奇数，再多补一个 multiple。
        if pad_h == 0 and (height // multiple) % 2 == 1:
            pad_h = multiple
        if pad_w == 0 and (width // multiple) % 2 == 1:
            pad_w = multiple
        if pad_h == 0 and pad_w == 0:
            return x, None
        # 对称补边（左右/上下各一半，余数给右侧/下侧）
        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top
        padded = torch.nn.functional.pad(
            x, (left, right, top, bottom), mode="replicate")
        return padded, (left, top, height, width)

    @staticmethod
    def _crop_padded(x, target_shape, offsets):
        left, top, height, width = offsets
        return x[..., top:top + height, left:left + width]

    # ---------------- 描述 ----------------

    def describe(self):
        lines = [
            "=" * 66,
            "Ryu 2022 baseline (real-valued, single U-Net)",
            "=" * 66,
            f"unet_style   : {self.unet_style}",
            f"unet_backend : {self.unet_backend}",
            f"U-Net        : num_features_init={self.num_features_init}, "
            f"num_down={self.num_down}, max_features={self.max_features}, "
            f"level channels={self.unet.level_channels}, "
            f"stride={self.down_stride}",
            f"bottleneck channels: {self.bottleneck_channels}",
            f"fuse_mode: {self.fuse_mode}",
            f"output activation: {type(self.output_activation).__name__}",
            f"injection params: {self.injection_parameters():,}",
            f"total trainable params: {count_parameters(self):,}",
            "v11 injection increment: 0",
            "=" * 66,
        ]
        return "\n".join(lines)

    def injection_parameters(self):
        return count_parameters(self.embed_distance)

    @staticmethod
    def build_unet_only(**kwargs):
        """独立构建一个纯 HoloNet U-Net（无参数注入），便于 A/B 检查。"""
        return build_holonet_unet(**kwargs)


def load_weights_auto(net, path, verbose=True):
    """Load nested weights or migrate the legacy unfolded keys by renaming only."""
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    expected = set(net.state_dict())
    if set(state) != expected:
        converted = convert_unfolded_to_nested(
            state,
            num_down=net.num_down,
            src_prefix="unet.",
            dst_prefix="unet.net.",
        )
        if set(converted) == expected:
            state = converted
            source_layout = "legacy unfolded -> official nested (key rename only)"
        else:
            source_layout = "unmatched"
    else:
        source_layout = "official nested"

    missing, unexpected = net.load_state_dict(state, strict=True)
    if verbose:
        print(f"[load_weights_auto] {os.path.basename(path)}: "
              f"layout={source_layout}, "
              f"missing={len(missing)}, unexpected={len(unexpected)}")
    return missing, unexpected


if __name__ == "__main__":
    print("=" * 70)
    print("ryu_net.py self-check (official HoloNet Unet + parameter hook)")
    print("=" * 70)

    common = dict(in_channels=1, num_features_init=8, num_down=4,
                  max_features=128, fuse_mode="sum")
    net = DepthEmbeddedPhaseOnlyUnet(**common).eval()
    print(net.describe())
    amp = torch.rand(2, 1, 64, 128)
    z = torch.tensor([190e-3, 215e-3])
    with torch.no_grad():
        phase = net(amp, z=z)
    print(f"forward out: {tuple(phase.shape)}, finite={bool(torch.isfinite(phase).all())}")
    assert phase.shape == (2, 1, 64, 128)
    assert torch.isfinite(phase).all()
    print("\nOK")
