"""Depth-only NetB: initial phase, target-to-SLM propagation, final phase."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from config import DEFAULT_PROPAGATION, DEPTH_RANGE, PITCH, WAVELENGTH
from depth_embedding import DepthEmbeddingBlock, ScalarNormalizer
from holonet_unet import HoloNetUnet, count_parameters
from propagation import get_propagation, propagate_reconstruct


class HoloNetSubnetwork(nn.Module):
    """Add one depth embedding to the U-Net bottleneck before decoding."""

    def __init__(self, in_channels, **unet_kwargs):
        super().__init__()
        self.unet = HoloNetUnet(in_channels=in_channels, **unet_kwargs)
        self.norm_distance = ScalarNormalizer(*DEPTH_RANGE)
        self.embed_distance = DepthEmbeddingBlock(self.unet.center_channels)
        self.output_activation = nn.Hardtanh(-math.pi, math.pi)

    def forward(self, x, depth):
        bias = self.embed_distance(self.norm_distance(depth))
        return self.output_activation(self.unet(x, parameter_bias=bias))


class RyuNetB(nn.Module):
    """Cascade two independent HoloNet-style U-Nets at fixed wavelength and pitch."""

    def __init__(self, propagation_backend=DEFAULT_PROPAGATION):
        super().__init__()
        get_propagation(propagation_backend)
        self.propagation_backend = propagation_backend
        channels = (16, 128, 256, 256, 256)
        stride = 4
        num_down = len(channels) - 1
        kwargs = dict(channel_schedule=channels, num_features_init=channels[0],
                      num_down=num_down, down_stride=stride)
        self.divisible_by = stride ** num_down
        self.initial_phase = HoloNetSubnetwork(in_channels=1, **kwargs)
        self.final_phase = HoloNetSubnetwork(in_channels=2, **kwargs)

    def forward(self, x, *, z, return_aux=False):
        """Accept an amplitude or complex target of shape (B, 1, H, W); z is in meters."""
        amplitude = (x.abs() if x.is_complex() else x).float()
        depth = torch.as_tensor(z, dtype=amplitude.dtype, device=amplitude.device).reshape(-1)
        batch = amplitude.size(0)
        if depth.numel() == 1:
            depth = depth.expand(batch)
        elif depth.numel() != batch:
            raise ValueError(f"Expected one depth per image ({batch}), got {depth.numel()}.")

        height, width = amplitude.shape[-2:]
        pad_h, pad_w = (-height) % self.divisible_by, (-width) % self.divisible_by
        top, left = pad_h // 2, pad_w // 2
        if pad_h or pad_w:
            amplitude = F.pad(amplitude, (left, pad_w - left, top, pad_h - top),
                              mode="replicate")

        initial_phase = self.initial_phase(amplitude, depth)
        target_field = torch.polar(amplitude, initial_phase)
        # Reverse the reconstruction direction to propagate from the target to the SLM.
        slm_field = torch.cat([
            propagate_reconstruct(field.unsqueeze(0), z=-distance,
                                  wavelength=WAVELENGTH, pitch=PITCH,
                                  backend=self.propagation_backend)
            for field, distance in zip(target_field, depth)
        ])
        slm_input = torch.cat((slm_field.abs(), slm_field.angle()), dim=1)
        phase = self.final_phase(slm_input, depth)[..., top:top + height, left:left + width]

        if return_aux:
            return phase, initial_phase[..., top:top + height, left:left + width]
        return phase

    def describe(self):
        return (f"Native Ryu NetB: two depth-conditioned U-Nets, stride 4, "
                f"{WAVELENGTH * 1e9:.0f} nm / {PITCH * 1e6:.2f} um, "
                f"{self.propagation_backend}, {count_parameters(self):,} trainable parameters")
