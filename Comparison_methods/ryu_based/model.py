"""
Public entry points for the depth / wavelength / pitch conditioned HoloNet baseline.
"""

UNET_STYLE = "patched"
UNET_BACKEND = "official"


# =====================================================================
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

_import_official_unet_modules = import_official_unet_modules


# =====================================================================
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
# =====================================================================


class RyuHoloNet(DepthEmbeddedPhaseOnlyUnet):

    def __init__(self, **kwargs):
        kwargs.setdefault("unet_style", UNET_STYLE)
        kwargs.setdefault("unet_backend", UNET_BACKEND)
        super().__init__(**kwargs)


if __name__ == "__main__":
    import torch

    print(f"UNET_STYLE   = {UNET_STYLE}")
    print(f"UNET_BACKEND = {UNET_BACKEND}")
    print()

    net = RyuHoloNet(in_channels=1, nf0=8, num_down=4, max_channels=128,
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
