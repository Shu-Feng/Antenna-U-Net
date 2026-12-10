"""
Public entry points for the Net-B cascade.
"""
from config import NET_KWARGS, PITCH_VALUES, WAVELENGTHS
from depth_embedding import DepthEmbeddingBlock
from holonet_unet import HoloNetUnet, build_holonet_unet, count_parameters
from ryu_net import (
    DEFAULT_DISTANCE_RANGE,
    DEFAULT_PITCH,
    DEFAULT_WAVELENGTH,
    HoloNetSubnetwork,
    RyuHoloNet,
    load_weights,
)

__all__ = [
    "RyuHoloNet",
    "HoloNetSubnetwork",
    "HoloNetUnet",
    "DepthEmbeddingBlock",
    "build_holonet_unet",
    "count_parameters",
    "load_weights",
    "NET_KWARGS",
    "WAVELENGTHS",
    "PITCH_VALUES",
    "DEFAULT_DISTANCE_RANGE",
    "DEFAULT_WAVELENGTH",
    "DEFAULT_PITCH",
]

if __name__ == "__main__":
    import torch

    net = RyuHoloNet(**NET_KWARGS)
    print(net.describe())

    with torch.no_grad():
        amplitude = torch.rand(1, 1, 256, 256)
        phase = net(amplitude, z=205e-3, wavelength=532e-9, pitch=3.6e-6)
    print(f"\nforward out: {tuple(phase.shape)}, "
          f"range [{phase.min():.4f}, {phase.max():.4f}]")
    assert phase.shape == (1, 1, 256, 256)
    assert torch.isfinite(phase).all()
    print("OK")
