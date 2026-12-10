r"""
门面（facade）—— 保持既有脚本的 import 与开关用法完全不变。

==============================================================================
网络部分已经拆成三个独立模块
==============================================================================
    holonet_unet.py     HoloNet 官方 Unet 的取用 + 参数补丁挂钩（骨架）
    depth_embedding.py  Ryu 的 depth embedding block（参数补丁本身）
    ryu_net.py          组装：HoloNet 单路 U-Net + 补丁（`DepthEmbeddedPhaseOnlyUnet`）

本文件只做三件事：
    ① 持有两个开关（`UNET_STYLE` / `UNET_BACKEND`）并 re-export 上述模块；
    ② 提供 `RyuNet`，在构造时读取开关并继承组装层；
    ③ 把旧脚本用到的私有名（`_import_official_unet_modules` 等）转发出去。

==============================================================================
两个开关
==============================================================================
UNET_STYLE
    "patched"   ★ 默认。直接构造 HoloNet 官方的 `Unet` 类（**一行不改**），
                参数补丁挂在最内层 UpBlock 的 forward_pre_hook 上。
                → 论文可写 "we use HoloNet's `Unet` class unmodified;
                  the parameter patch is a single forward pre-hook."
UNET_BACKEND
    "official" 使用本目录内置的 HoloNet prototyping U-Net。
    本版本不搜索或导入外部 HoloNet 仓库。
"""

# =====================================================================
# 开关（保持模块级可变 —— 既有脚本会直接赋值，例如 check_equivalence.py）
# =====================================================================

UNET_STYLE = "patched"      # HoloNet 官方嵌套 Unet + 瓶颈补丁
UNET_BACKEND = "official"   # 使用本目录内置的 HoloNet prototyping 代码


# =====================================================================
# re-export：骨架
# =====================================================================

from holonet_unet import (  # noqa: E402
    STYLES,
    HoloNetUnet,
    build_holonet_unet,
    count_parameters,
    find_patch_point,
    import_official_unet_modules,
    resolve_unet_modules,
)

# 旧私有名兼容（check_equivalence.py 用的是带下划线的名字）
_import_official_unet_modules = import_official_unet_modules


# =====================================================================
# re-export：参数补丁 + 组装层
# =====================================================================

from depth_embedding import (  # noqa: E402
    DepthEmbeddingBlock,
    ParameterEmbeddingBlock,
    ScalarNormalizer,
)

from ryu_net import (  # noqa: E402
    DEFAULT_DISTANCE_RANGE,
    DepthEmbeddedPhaseOnlyUnet,
    load_weights_auto,
)


# =====================================================================
# Ryu 模型：构造时读取本模块的两个开关
# =====================================================================


class RyuNet(DepthEmbeddedPhaseOnlyUnet):
    """Ryu model with the current U-Net settings as constructor defaults."""

    def __init__(self, **kwargs):
        kwargs.setdefault("unet_style", UNET_STYLE)
        kwargs.setdefault("unet_backend", UNET_BACKEND)
        super().__init__(**kwargs)


if __name__ == "__main__":
    import torch

    print(f"UNET_STYLE   = {UNET_STYLE}")
    print(f"UNET_BACKEND = {UNET_BACKEND}")
    print()

    net = RyuNet(in_channels=1, nf0=8, num_down=4, max_channels=128,
                 fuse_mode="sum")
    print(net.describe())

    with torch.no_grad():
        amp = torch.rand(1, 1, 64, 128)
        phase = net(amp, wavelength=532e-9, z=205e-3, pitch=3.6e-6)
    print(f"\nforward out: {tuple(phase.shape)}, "
          f"range [{phase.min():.4f}, {phase.max():.4f}]")
    assert phase.shape == (1, 1, 64, 128)
    assert torch.isfinite(phase).all()
    print("OK")
