r"""
HoloNet U-Net 骨架 —— 官方代码的**原样**取用 + 一处「参数补丁」挂钩。

==============================================================================
这个文件回答一个问题：能不能直接在 HoloNet 原版网络上「打补丁」？
==============================================================================

能。而且本文件就是这么做的。

Ryu 2022 没有公开源码，他论文里明确只引用了 HoloNet 的**结构**：
    "The proposed network consists of an encoder, a decoder, and a depth embedding
     block. The structures of the encoder and the decoder refer to HoloNet [18]"
    "The encoder and the decoder refer to HoloNet [18], but we set strides to 4,
     initially 2."
所以「HoloNet 结构 + 参数补丁」正是 Ryu 本人的做法，不是我们的简化。

本文件提供两种 style，**两者逐位等价**（见 check_equivalence.py 第 [1] 节）：

  style="patched"   ★ 默认，主表用
      直接用 HoloNet 官方的 `Unet` 类构造，**一行不改**。
      补丁挂在「最内层 UpBlock」的 `forward_pre_hook` 上，
      把 (B,C,1,1) 的偏置加到瓶颈特征上。
      → 论文可写："we use HoloNet's `Unet` class unmodified; the parameter
        patch is a single forward pre-hook at the bottleneck."

  style="unfolded"
      把官方嵌套写法机械展开成显式 encoder/decoder 列表，补丁直接加在瓶颈张量上。
      好处：无隐式状态、断点调试直观；且支持 `down_stride != 2`
      （官方 DownBlock/UpBlock 把 stride=2 写死了）。
      注意：旧版权重（2026-09 之前训练的）用的是这一套键名，
      换到 "patched" 需要过一次 `convert_unfolded_to_nested()`（纯改名，无损）。

==============================================================================
为什么必须「挂钩子」而不能直接改官方 forward
==============================================================================
官方 Unet 的瓶颈是**藏起来**的：

    # Unet.__init__ —— 由内向外包
    self.unet_block = UnetSkipConnectionBlock(...)                 # 最内层
    for i in reversed(range(num_down - 1)):
        self.unet_block = UnetSkipConnectionBlock(..., submodule=self.unet_block)

    # UnetSkipConnectionBlock.forward
    def forward(self, x):
        forward_passed = self.model(x)        # model = [DownBlock, (sub), UpBlock]
        return torch.cat([x, forward_passed], 1)

最内层 `submodule is None`，所以 `model = [DownBlock, UpBlock]`；
**瓶颈 = `DownBlock(x)` 的输出**，立刻被 `UpBlock` 吃掉，
中间没有模块边界可以插入任何东西。

于是「保留官方类原样」的前提下，注入只有三条路：
    ① 挂 `forward_pre_hook`（本文件 style="patched" 采用）
    ② monkey-patch `UpBlock.forward`
    ③ 展开成显式列表（本文件 style="unfolded"）
三者数值等价 —— 补丁的**数值语义**是「瓶颈加 (B,C,1,1) 偏置」，与挂法无关。
"""

import os
import sys

import torch
import torch.nn as nn

# This is the same Unet class used by HoloNet's PhaseOnlyUnet. The dependency
# is vendored inside this directory, so importing it never reaches outside the
# clean baseline folder.
from utils.pytorch_prototyping.pytorch_prototyping import Unet


# =====================================================================
# 一、官方类的取用
# =====================================================================

def import_official_unet_modules():
    """Load the vendored HoloNet prototyping U-Net, with no external paths."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here in sys.path:
        sys.path.remove(here)
    sys.path.insert(0, here)
    try:
        from utils.pytorch_prototyping.pytorch_prototyping import (
            Conv2dSame as OfficialConv2dSame,
            DownBlock as OfficialDownBlock,
            Unet as OfficialUnet,
            UpBlock as OfficialUpBlock,
        )
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "找不到本目录内置的 HoloNet U-Net 依赖："
            "utils/pytorch_prototyping/pytorch_prototyping.py"
        ) from exc
    return OfficialUnet, OfficialConv2dSame, OfficialDownBlock, OfficialUpBlock


# 旧名兼容（内部脚本仍可能使用带下划线的私有名）
_import_official_unet_modules = import_official_unet_modules


# =====================================================================
# 二、内置逐行复刻（backend == "local" 时用；与官方仅差「类从哪来」）
# =====================================================================


class Conv2dSame(nn.Module):
    """官方 Conv2dSame 的逐行复刻：ReflectionPad2d 补边 + 3x3 保持尺寸。"""

    def __init__(self, in_channels, out_channels, kernel_size, bias=True,
                 padding_layer=nn.ReflectionPad2d):
        super().__init__()
        ka = kernel_size // 2
        kb = ka - 1 if kernel_size % 2 == 0 else ka
        self.net = nn.Sequential(
            padding_layer((ka, kb, ka, kb)),
            nn.Conv2d(in_channels, out_channels, kernel_size, bias=bias, stride=1),
        )
        self.weight = self.net[1].weight
        self.bias = self.net[1].bias

    def forward(self, x):
        return self.net(x)


class DownBlock(nn.Module):
    """官方 DownBlock 的逐行复刻（stride 固定 2，kernel 固定 4，pad 1）。

    额外支持 stride=4 以复现 Ryu 自述 "we set strides to 4, initially 2"。
    通用公式 k = s + 2*(s//2)、p = s//2：
        stride=2 -> kernel=4, pad=1（= 官方源码，数值等价）
        stride=4 -> kernel=8, pad=2
    """

    def __init__(self, in_channels, out_channels, prep_conv=True,
                 middle_channels=None, use_dropout=False, dropout_prob=0.1,
                 norm=nn.BatchNorm2d, stride=2):
        super().__init__()
        if middle_channels is None:
            middle_channels = in_channels

        net = []
        if prep_conv:
            net += [
                nn.ReflectionPad2d(1),
                nn.Conv2d(in_channels, middle_channels, kernel_size=3,
                          padding=0, stride=1,
                          bias=True if norm is None else False),
            ]
            if norm is not None:
                net += [norm(middle_channels, affine=True)]
            net += [nn.LeakyReLU(0.2, True)]
            if use_dropout:
                net += [nn.Dropout2d(dropout_prob, False)]

        pad = stride // 2
        kernel = stride + 2 * pad
        net += [
            nn.ReflectionPad2d(pad),
            nn.Conv2d(middle_channels, out_channels, kernel_size=kernel,
                      padding=0, stride=stride,
                      bias=True if norm is None else False),
        ]
        if norm is not None:
            net += [norm(out_channels, affine=True)]
        net += [nn.LeakyReLU(0.2, True)]
        if use_dropout:
            net += [nn.Dropout2d(dropout_prob, False)]

        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x)


class UpBlock(nn.Module):
    """官方 UpBlock 的逐行复刻（transpose: ConvTranspose2d(k=4, s=2, p=1)）。

    通用公式同样 k = s + 2*(s//2)、p = s//2（转置卷积要求 (H-1)*s-2p+k == s*H）。
    """

    def __init__(self, in_channels, out_channels, post_conv=True,
                 use_dropout=False, dropout_prob=0.1, norm=nn.BatchNorm2d,
                 upsampling_mode="transpose", stride=2):
        super().__init__()
        bias_flag = True if norm is None else False

        pad = stride // 2
        kernel = stride + 2 * pad

        net = []
        if upsampling_mode == "transpose":
            net += [
                nn.ConvTranspose2d(in_channels, out_channels,
                                   kernel_size=kernel, stride=stride,
                                   padding=pad, bias=bias_flag),
            ]
        elif upsampling_mode == "bilinear":
            net += [
                nn.UpsamplingBilinear2d(scale_factor=stride),
                Conv2dSame(in_channels, out_channels, kernel_size=3, bias=bias_flag),
            ]
        elif upsampling_mode == "nearest":
            net += [
                nn.UpsamplingNearest2d(scale_factor=stride),
                Conv2dSame(in_channels, out_channels, kernel_size=3, bias=bias_flag),
            ]
        else:
            raise ValueError(f"Unknown upsampling mode: {upsampling_mode}")

        if norm is not None:
            net += [norm(out_channels, affine=True)]
        net += [nn.ReLU(True)]
        if use_dropout:
            net += [nn.Dropout2d(dropout_prob, False)]

        if post_conv:
            net += [Conv2dSame(out_channels, out_channels, kernel_size=3,
                               bias=bias_flag)]
            if norm is not None:
                net += [norm(out_channels, affine=True)]
            net += [nn.ReLU(True)]
            if use_dropout:
                net += [nn.Dropout2d(dropout_prob, False)]

        self.net = nn.Sequential(*net)

    def forward(self, x, skipped=None):
        if skipped is not None:
            return self.net(torch.cat([skipped, x], dim=1))
        return self.net(x)


def resolve_unet_modules(backend):
    """按 backend 返回 (UnetCls, Conv2dSameCls, DownBlockCls, UpBlockCls)。"""
    if backend == "official":
        return import_official_unet_modules()
    raise ValueError("本版本只支持本目录内置的 official HoloNet U-Net backend。")


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# =====================================================================
# 三、style="patched"：官方 Unet 原样 + 一处补丁钩子
# =====================================================================


def find_patch_point(unet):
    """在官方嵌套 Unet 里定位「补丁注入点」= 最内层的 UpBlock。

    官方嵌套链：unet.unet_block -> .model[1] -> .model[1] -> ...（由外向内）
    最内层 block 的 `submodule is None`，所以 `model == [DownBlock, UpBlock]`
    （长度 2，没有中间的 submodule）。

    返回该 UpBlock 模块；调用方在它上面挂 forward_pre_hook，
    hook 收到的 input 就是瓶颈张量。
    """
    node = unet.unet_block
    depth = 0
    while len(node.model) > 2:
        node = node.model[1]
        depth += 1
    # 最内层：model = [DownBlock, UpBlock]
    assert len(node.model) == 2, (
        f"最内层 block 的 model 长度应为 2，实际 {len(node.model)}")
    return node.model[-1], depth


class HoloNetUnet(nn.Module):
    """★ 主路径：HoloNet 官方的 `Unet` 类**原样**构造 + 一处参数补丁挂钩。

    与官方 `holonet.py` 的 `PhaseOnlyUnet`（单路 U-Net）调用方式完全一致：

        net = [Unet(1, 1, num_features_init, num_down, max_features,
                    use_dropout=False, upsampling_mode='transpose',
                    norm=norm, outermost_linear=True),
               nn.Hardtanh(-math.pi, math.pi)]

    本类**不加 Hardtanh**（激活放在上游 ryu_net.py，与现版行为一致），
    也不碰 `Unet` 的任何一层 —— 只在最内层 UpBlock 上挂一个 pre-hook。

    参数名对齐 HoloNet：`num_features_init` / `max_features`
    （旧名 `nf0` / `max_channels` 仍接受，作兼容）。
    """

    def __init__(self, in_channels=1, out_channels=1,
                 num_features_init=8, num_down=4, max_features=128,
                 nf0=None, max_channels=None,
                 use_dropout=False, dropout_prob=0.1,
                 upsampling_mode="transpose", norm=nn.BatchNorm2d,
                 outermost_linear=True, backend="official"):
        super().__init__()

        # 旧名兼容
        if nf0 is not None:
            num_features_init = nf0
        if max_channels is not None:
            max_features = max_channels

        if backend != "official":
            raise ValueError(
                "style='patched' 要求 backend='official'（必须用官方 Unet 类才有意义）。"
                f"当前 backend={backend!r}；"
                "若没有官方 utils，请改用 style='unfolded'。")

        self.backend = backend
        self.style = "patched"
        self.num_down = num_down
        self.num_features_init = num_features_init
        self.max_features = max_features
        self.level_channels = [min(2 ** k * num_features_init, max_features)
                               for k in range(num_down)]
        self.center_channels = self.level_channels[-1]

        # ---- 与 HoloNet 的 PhaseOnlyUnet 相同的调用方式（位置参数 + 关键字）----
        # Same construction form as HoloNet's PhaseOnlyUnet:
        #   Unet(1, 1, num_features_init, num_down, max_features, ...)
        self.net = Unet(
            in_channels,
            out_channels,
            num_features_init,
            num_down,
            max_features,
            use_dropout=use_dropout,
            upsampling_mode=upsampling_mode,
            norm=norm,
            outermost_linear=outermost_linear,
        )

        # ---- 唯一的一处改动：在最内层 UpBlock 上挂补丁钩子 ----
        # ⚠️ 不要把补丁点存成 self.patch_point —— 那会把它**重复注册**成子模块，
        #    state_dict 里会凭空多出一份 `patch_point.*` 副本（实测 6 个键）。
        #    改用下面的 property 惰性查，子模块注册表保持与官方 Unet 完全一致。
        patch_point, self._patch_depth = find_patch_point(self.net)
        self._parameter_patch = None
        self._hook_handle = patch_point.register_forward_pre_hook(
            self._apply_parameter_patch)

    @property
    def patch_point(self):
        """补丁注入点（最内层 UpBlock）。惰性查，不注册为子模块。"""
        return find_patch_point(self.net)[0]

    @property
    def patch_depth(self):
        """补丁点所在的嵌套层号（0 = 最外层）。"""
        return self._patch_depth

    # ---------------- 补丁 ----------------

    def _apply_parameter_patch(self, module, args):
        """forward_pre_hook：把 (B,C,1,1) 偏置加到瓶颈张量上。

        返回新 args 元组即替换该模块的输入（PyTorch 的 pre-hook 语义）。
        返回 None 表示不修改 —— 补丁未设置时走这条路，
        因此**不带补丁的前向与官方 Unet 逐位相同**。
        """
        patch = self._parameter_patch
        if patch is None:
            return None
        return (args[0] + patch,) + tuple(args[1:])

    # ---------------- 前向 ----------------

    def forward(self, x, parameter_bias=None):
        """x: (B,C,H,W)。parameter_bias: (B,C_bottleneck,1,1) 或 None。

        用 try/finally 保证异常时也清空补丁，避免污染下一次前向。
        """
        self._parameter_patch = parameter_bias
        try:
            return self.net(x)
        finally:
            self._parameter_patch = None

    def remove_patch_hook(self):
        """注销补丁钩子（导出 ONNX / TorchScript 前调用）。"""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def __repr__(self):
        return (f"HoloNetUnet(style='patched', backend={self.backend!r}, "
                f"num_features_init={self.num_features_init}, "
                f"num_down={self.num_down}, max_features={self.max_features}, "
                f"level_channels={self.level_channels}, "
                f"patch_point=innermost UpBlock @ depth {self.patch_depth})")


# =====================================================================
# 四、style="unfolded"：官方嵌套写法的机械展开（旧版权重键名）
# =====================================================================
#
# 官方 Unet 的嵌套写法（pytorch_prototyping.Unet.__init__ 原样）：
#     unet_block = UnetSkipConnectionBlock(c, c, submodule=None)          # 最内层
#     for i in reversed(range(num_down - 1)):
#         unet_block = UnetSkipConnectionBlock(c_i, c_{i+1}, submodule=unet_block)
#     # 构造顺序：最内层先建，然后由内向外包。
#     # 每个 block: model = [DownBlock, (submodule), UpBlock]，forward = cat([x, model(x)], 1)
#
# 展开推导（记 level k 通道数 c_k = min(2^k * nf0, max_channels)）：
#     a_0 = in_layer(x)                      # c_0 @ level 0
#     a_k = Down_{k-1}(a_{k-1})              # c_k @ level k,  k = 1..num_down-1
#     b   = Down_c(a_{num_down-1})           # c_{num_down} @ level num_down  ← 瓶颈
#     h   = Up_c(b) ; h = cat([a_{num_down-1}, h], 1)        # 2*c_{num_down-1}
#     for k = num_down-2 .. 0:
#         h = Up_k(h) ; h = cat([a_k, h], 1)                 # 2*c_k
#     out = out_layer(h)                     # Conv2dSame(2*nf0, out_channels)
#
# ⚠️ 一个容易搞错的通道数细节：最内层 block 是
#       UnetSkipConnectionBlock(outer=c, inner=c, submodule=None)
#    它的 UpBlock 是 UpBlock(inner_nc, outer_nc) = UpBlock(c, c)（**不是** 2c → c），
#    因为 submodule=None 时不发生任何 cat 拼接。中间层才是 UpBlock(2*inner, outer)。
#    展开时必须把这两类分开，否则最内层通道数会错。


class UnfoldedHoloNetUnet(nn.Module):
    """官方 Unet 的显式展开版（键名与 2026-09 之前训练的权重一致）。"""

    def __init__(self, in_channels=1, out_channels=1,
                 num_features_init=8, num_down=4, max_features=128,
                 nf0=None, max_channels=None,
                 use_dropout=False, dropout_prob=0.1,
                 upsampling_mode="transpose", norm=nn.BatchNorm2d,
                 outermost_linear=True, down_stride=2, center_norm=None,
                 backend="official"):
        super().__init__()
        assert num_down > 0, "Need at least one downsampling layer in UNET."

        if nf0 is not None:
            num_features_init = nf0
        if max_channels is not None:
            max_features = max_channels

        UnetCls, Conv2dSameImpl, DownBlockImpl, UpBlockImpl = \
            resolve_unet_modules(backend)
        self.backend = backend
        self.style = "unfolded"
        self.official_unet_cls = UnetCls

        self.num_down = num_down
        self.num_features_init = num_features_init
        self.max_features = max_features
        self.down_stride = down_stride
        self.upsampling_mode = upsampling_mode

        self.level_channels = [min(2 ** k * num_features_init, max_features)
                               for k in range(num_down)]

        # ---- in_layer（官方：Conv2dSame(in, nf0, k=3) -> norm -> LReLU） ----
        in_layer = [Conv2dSameImpl(in_channels, num_features_init, kernel_size=3,
                                   bias=True if norm is None else False)]
        if norm is not None:
            in_layer += [norm(num_features_init, affine=True)]
        in_layer += [nn.LeakyReLU(0.2, True)]
        if use_dropout:
            in_layer += [nn.Dropout2d(dropout_prob)]
        self.in_layer = nn.Sequential(*in_layer)

        # ---- encoder: Down_{k-1}: c_k -> c_{k+1} ----
        self.down_blocks = nn.ModuleList()
        for k in range(num_down - 1):
            if backend == "local":
                self.down_blocks.append(
                    DownBlockImpl(self.level_channels[k],
                                  self.level_channels[k + 1],
                                  use_dropout=use_dropout,
                                  dropout_prob=dropout_prob,
                                  norm=norm, stride=down_stride))
            else:
                self.down_blocks.append(
                    DownBlockImpl(self.level_channels[k],
                                  self.level_channels[k + 1],
                                  use_dropout=use_dropout,
                                  dropout_prob=dropout_prob,
                                  norm=norm))

        # ---- 最内层：outer = inner = c_{num_down-1}，无 norm，UpBlock 是 c -> c ----
        # 官方 DownBlock/UpBlock 固定 stride=2，所以 down_stride != 2 时用内置实现。
        use_official_center = (backend == "official" and down_stride == 2)
        center_channels = self.level_channels[-1]
        self.center_channels = center_channels
        if use_official_center:
            self.center_down = DownBlockImpl(
                center_channels, center_channels,
                use_dropout=use_dropout, dropout_prob=dropout_prob,
                norm=center_norm)
            self.center_up = UpBlockImpl(
                center_channels, center_channels,
                use_dropout=use_dropout, dropout_prob=dropout_prob,
                norm=center_norm, upsampling_mode=upsampling_mode)
        else:
            self.center_down = DownBlock(
                center_channels, center_channels,
                use_dropout=use_dropout, dropout_prob=dropout_prob,
                norm=center_norm, stride=down_stride)
            self.center_up = UpBlock(
                center_channels, center_channels,
                use_dropout=use_dropout, dropout_prob=dropout_prob,
                norm=center_norm, upsampling_mode=upsampling_mode,
                stride=down_stride)

        # ---- decoder: Up_k: 2*c_{k+1} -> c_k ----
        self.up_blocks = nn.ModuleList()
        for k in range(num_down - 2, -1, -1):
            if backend == "official" and down_stride == 2:
                self.up_blocks.append(
                    UpBlockImpl(2 * self.level_channels[k + 1],
                                self.level_channels[k],
                                use_dropout=use_dropout,
                                dropout_prob=dropout_prob,
                                norm=norm, upsampling_mode=upsampling_mode))
            else:
                self.up_blocks.append(
                    UpBlock(2 * self.level_channels[k + 1],
                            self.level_channels[k],
                            use_dropout=use_dropout,
                            dropout_prob=dropout_prob,
                            norm=norm, upsampling_mode=upsampling_mode,
                            stride=down_stride))

        # ---- out_layer（官方：Conv2dSame(2*nf0, out, k=3)） ----
        out_layer = [Conv2dSameImpl(2 * num_features_init, out_channels,
                                    kernel_size=3,
                                    bias=outermost_linear or (norm is None))]
        if not outermost_linear:
            if norm is not None:
                out_layer += [norm(out_channels, affine=True)]
            out_layer += [nn.ReLU(True)]
            if use_dropout:
                out_layer += [nn.Dropout2d(dropout_prob)]
        self.out_layer = nn.Sequential(*out_layer)
        # 官方 Unet.__init__ 末尾也是这么做的：与 out_layer.0.weight 共享同一张量，
        # 不重复计参，可安全保留（保持 state_dict 键名与官方一致）。
        self.out_layer_weight = self.out_layer[0].weight

    # ---------------- 分两段，便于在瓶颈处插东西 ----------------

    def encode_to_bottleneck(self, x):
        """返回 (bottleneck, skips)。skips[k] 即展开式里的 a_k。"""
        h = self.in_layer(x)
        skips = [h]
        for down in self.down_blocks:
            h = down(h)
            skips.append(h)
        bottleneck = self.center_down(h)
        return bottleneck, skips

    def decode_from_bottleneck(self, bottleneck, skips):
        """从（可能被修改过的）瓶颈回到原分辨率的未激活输出。"""
        h = self.center_up(bottleneck)
        h = torch.cat([skips[-1], h], dim=1)
        for up, skip in zip(self.up_blocks, reversed(skips[:-1])):
            h = up(h)
            h = torch.cat([skip, h], dim=1)
        return self.out_layer(h)

    def forward(self, x, parameter_bias=None):
        """与 patched 版统一签名：parameter_bias 即瓶颈上要加的 (B,C,1,1) 偏置。"""
        bottleneck, skips = self.encode_to_bottleneck(x)
        if parameter_bias is not None:
            bottleneck = bottleneck + parameter_bias
        return self.decode_from_bottleneck(bottleneck, skips)

    # 旧名兼容
    def forward_official_style(self, x):
        return self.forward(x, parameter_bias=None)

    def __repr__(self):
        return (f"UnfoldedHoloNetUnet(style='unfolded', backend={self.backend!r}, "
                f"num_features_init={self.num_features_init}, "
                f"num_down={self.num_down}, max_features={self.max_features}, "
                f"level_channels={self.level_channels})")


# =====================================================================
# 五、工厂
# =====================================================================

STYLES = ("patched",)


def build_holonet_unet(style="patched", backend="official", **kwargs):
    """按 style 构造骨架。两种 style 的 forward 签名一致：
        forward(x, parameter_bias=None) -> 未激活输出
    """
    if style != "patched" or backend != "official":
        raise ValueError(
            "本版本只支持 style='patched', backend='official'，"
            "并使用本目录内置的 HoloNet U-Net。")
    return HoloNetUnet(backend=backend, **kwargs)


# =====================================================================
# 六、state_dict 键名转换（unfolded <-> nested）
# =====================================================================
#
# 两种 style 是同一网络的两种写法，权重一一对应，只是**键名不同**：
#     unfolded:  unet.in_layer.*  unet.down_blocks.{k}.*  unet.center_down.*
#                unet.center_up.*  unet.up_blocks.{k}.*  unet.out_layer.*
#     nested:    unet.in_layer.*  unet.unet_block.model.1.model.1...model.0.*
#                unet.out_layer.*
# 所以转换是**纯改名**，无损。
#
# 官方嵌套链的访问路径（记 depth 为层号，最外层 0）：
#     chain[depth] 的路径前缀 = "unet_block" + ".model.1" * depth
#     该层 DownBlock = prefix + ".model.0"
#     该层 UpBlock   = prefix + ".model.2"（中间层）/ ".model.1"（最内层）


def _nested_prefix(depth):
    return "unet_block" + ".model.1" * depth


def _unfolded_rel_to_nested_rel(rest, num_down):
    """unfolded 的相对键 -> nested（官方嵌套）的相对键；不属于骨架则返回 None。"""
    if rest.startswith(("in_layer.", "out_layer.", "out_layer_weight")):
        return rest
    if rest.startswith("center_down."):
        return _nested_prefix(num_down - 1) + ".model.0." + \
            rest[len("center_down."):]
    if rest.startswith("center_up."):
        return _nested_prefix(num_down - 1) + ".model.1." + \
            rest[len("center_up."):]
    if rest.startswith("down_blocks."):
        index_str, _, tail = rest[len("down_blocks."):].partition(".")
        return _nested_prefix(int(index_str)) + ".model.0." + tail
    if rest.startswith("up_blocks."):
        index_str, _, tail = rest[len("up_blocks."):].partition(".")
        # unfolded up_blocks[j] <-> 官方嵌套链第 (num_down-2-j) 层
        return _nested_prefix(num_down - 2 - int(index_str)) + ".model.2." + tail
    return None


def _nested_rel_to_unfolded_rel(rest, num_down):
    """nested（官方嵌套）的相对键 -> unfolded 的相对键；不属于骨架则返回 None。

    ⚠️ 这里有个**容易踩的歧义**：嵌套步 `.model.1`（走向下一层）
       和最内层 UpBlock 的槽位 `.model.1` **写法完全一样**。
    例如 num_down=4 时最内层 UpBlock 的路径是
       unet_block.model.1.model.1.model.1.model.1.net.0.bias
    前面 3 个 `.model.1` 是嵌套，最后 1 个是槽位。

    判据：只有在 `.model.1` **后面还跟着 `model`** 时才算嵌套步；
    槽位后面跟的是该模块自己的内部路径（`net.` 开头）。
    """
    if rest.startswith(("in_layer.", "out_layer.", "out_layer_weight")):
        return rest
    if not rest.startswith("unet_block"):
        return None

    tokens = rest.split(".")
    cursor = 1
    depth = 0
    while (cursor + 3 < len(tokens)
           and tokens[cursor] == "model" and tokens[cursor + 1] == "1"
           and tokens[cursor + 2] == "model"):
        depth += 1
        cursor += 2

    if cursor + 1 >= len(tokens) or tokens[cursor] != "model":
        return None
    slot = int(tokens[cursor + 1])
    tail = ".".join(tokens[cursor + 2:])

    is_center = (depth == num_down - 1)
    if slot == 0:
        head = "center_down" if is_center else f"down_blocks.{depth}"
    else:
        head = "center_up" if is_center else f"up_blocks.{num_down - 2 - depth}"
    return f"{head}.{tail}" if tail else head


def convert_unfolded_to_nested(state_dict, num_down=4,
                               src_prefix="", dst_prefix="net.", verbose=False):
    """把 unfolded 键名转成 nested（官方嵌套）键名 —— **纯改名，无损**。

    用于让旧版训练权重（unfolded 键名）直接加载进 style="patched" 的模型。

    src_prefix
        源 state_dict 里骨架的前缀。骨架本身就是顶层时传 ""（自检用法）；
        骨架挂在 `self.unet` 下时传 "unet."。
    dst_prefix
        目标里骨架的前缀。patched 版的官方 Unet 存在 `self.net` 下，
        所以通常是 "net."；挂在 `self.unet` 下时是 "unet.net."。
    """
    out = {}
    for key, value in state_dict.items():
        if src_prefix:
            if not key.startswith(src_prefix):
                out[key] = value
                continue
            rel = key[len(src_prefix):]
            new_rel = _unfolded_rel_to_nested_rel(rel, num_down)
            out[dst_prefix + (new_rel if new_rel is not None else rel)] = value
        else:
            new_rel = _unfolded_rel_to_nested_rel(key, num_down)
            out[(dst_prefix + new_rel) if new_rel is not None else key] = value
    if verbose:
        print(f"[unfolded->nested] {len(state_dict)} -> {len(out)} 个键")
    return out


def convert_nested_to_unfolded(state_dict, num_down=4,
                               src_prefix="net.", dst_prefix="", verbose=False):
    """convert_unfolded_to_nested 的逆变换（前缀含义同上，方向相反）。"""
    out = {}
    for key, value in state_dict.items():
        if src_prefix:
            if not key.startswith(src_prefix):
                out[key] = value
                continue
            rel = key[len(src_prefix):]
            new_rel = _nested_rel_to_unfolded_rel(rel, num_down)
            out[dst_prefix + (new_rel if new_rel is not None else rel)] = value
        else:
            new_rel = _nested_rel_to_unfolded_rel(key, num_down)
            out[(dst_prefix + new_rel) if new_rel is not None else key] = value
    if verbose:
        print(f"[nested->unfolded] {len(state_dict)} -> {len(out)} 个键")
    return out


if __name__ == "__main__":
    print("=" * 70)
    print("holonet_unet.py 自检（CPU，小尺寸）")
    print("=" * 70)
    cfg = dict(in_channels=1, out_channels=1, num_features_init=8, num_down=4,
               max_features=128, use_dropout=False, upsampling_mode="transpose",
               norm=nn.BatchNorm2d, outermost_linear=True)

    patched = build_holonet_unet(style="patched", backend="official", **cfg).eval()
    unfolded = build_holonet_unet(style="unfolded", backend="official", **cfg).eval()
    p_p = count_parameters(patched)
    p_u = count_parameters(unfolded)
    print(f"patched  参数量: {p_p:,}")
    print(f"unfolded 参数量: {p_u:,}")
    print(f"差值          : {p_u - p_p:+,}")
    assert p_p == p_u, "两种 style 参数量应相同"

    # 灌同一份权重：unfolded -> nested
    sd_unf = unfolded.state_dict()
    sd_nested = convert_unfolded_to_nested(sd_unf, num_down=4,
                                           src_prefix="", dst_prefix="net.")
    missing, unexpected = patched.load_state_dict(sd_nested, strict=False)
    print(f"权重迁移: missing={len(missing)}, unexpected={len(unexpected)}")
    assert not missing and not unexpected, (missing[:5], unexpected[:5])

    torch.manual_seed(0)
    x = torch.rand(1, 1, 64, 128)
    with torch.no_grad():
        bias = torch.randn(1, patched.center_channels, 1, 1)
        y_p_plain = patched(x)
        y_u_plain = unfolded(x)
        y_p = patched(x, parameter_bias=bias)
        y_u = unfolded(x, parameter_bias=bias)
    d_plain = (y_p_plain - y_u_plain).abs().max().item()
    d_patch = (y_p - y_u).abs().max().item()
    print(f"无补丁  max|patched - unfolded| = {d_plain:.4e}")
    print(f"有补丁  max|patched - unfolded| = {d_patch:.4e}")
    assert d_plain == 0.0 and d_patch == 0.0, "两种 style 必须逐位等价"

    # 往返转换
    sd_back = convert_nested_to_unfolded(sd_nested, num_down=4,
                                         src_prefix="net.", dst_prefix="")
    assert set(sd_back.keys()) == set(sd_unf.keys()), "往返键名应完全一致"
    print("往返键名一致 ✓")
    print("\nOK")
