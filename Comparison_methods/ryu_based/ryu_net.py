"""
HoloNet single-U-Net backbone with one embedding block per scalar condition.
"""

import math
import os

import torch
import torch.nn as nn

from depth_embedding import DepthEmbeddingBlock, ScalarNormalizer
from holonet_unet import (
    build_holonet_unet,
    convert_unfolded_to_nested,
    count_parameters,
)

DEFAULT_DISTANCE_RANGE = (180e-3, 230e-3)
DEFAULT_WAVELENGTH_RANGE = (473e-9, 660e-9)
DEFAULT_PITCH_RANGE = (3.6e-6, 3.74e-6)


class DepthEmbeddedPhaseOnlyUnet(nn.Module):
    """
    HoloNet `PhaseOnlyUnet` + one depth / wavelength / pitch embedding block.

    The three embeddings are summed into a (B, C, 1, 1) bias that is added to
    the bottleneck latent vector of the single U-Net.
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

        if nf0 is not None:
            num_features_init = nf0
        if max_channels is not None:
            max_features = max_channels

        if unet_style != "patched":
            raise ValueError(
                "only the official nested Unet + patched bottleneck path is kept;"
                " the unfolded compatibility path is disabled.")
        if unet_backend != "official":
            raise ValueError(
                "only the vendored official HoloNet U-Net backend is used.")
        if down_stride != 2:
            raise ValueError(
                "official HoloNet DownBlock/UpBlock always use stride=2.")

        self.unet_style = unet_style
        self.unet_backend = unet_backend
        self.num_down = num_down
        self.num_features_init = num_features_init
        self.max_features = max_features
        self.down_stride = down_stride

        self.unet = build_holonet_unet(
            style=unet_style,
            backend=unet_backend,
            in_channels=in_channels,
            out_channels=out_channels,
            num_features_init=num_features_init,
            num_down=num_down,
            max_features=max_features,
            use_dropout=use_dropout,
            dropout_prob=dropout_prob,
            upsampling_mode=upsampling_mode,
            norm=norm,
            outermost_linear=outermost_linear,
        )

        self.bottleneck_channels = self.unet.center_channels
        self.fuse_mode = fuse_mode
        self.pad_to_divisible = pad_to_divisible
        self.divisible_by = down_stride ** num_down
        self.distance_range = tuple(distance_range)
        self.wavelength_range = tuple(wavelength_range)
        self.pitch_range = tuple(pitch_range)

        self.norm_distance = ScalarNormalizer(*distance_range)
        self.norm_wavelength = ScalarNormalizer(*wavelength_range)
        self.norm_pitch = ScalarNormalizer(*pitch_range)

        self.embed_distance = DepthEmbeddingBlock(
            self.bottleneck_channels, embed_hidden, embed_layers)
        self.embed_wavelength = DepthEmbeddingBlock(
            self.bottleneck_channels, embed_hidden, embed_layers)
        self.embed_pitch = DepthEmbeddingBlock(
            self.bottleneck_channels, embed_hidden, embed_layers)

        if fuse_mode != "sum":
            raise ValueError("fuse_mode='sum' only")
        self.fusion = None

        if output_activation == "hardtanh":
            self.output_activation = nn.Hardtanh(-math.pi, math.pi)
        elif output_activation == "tanh":
            self.output_activation = nn.Tanh()
        elif output_activation in (None, "none"):
            self.output_activation = nn.Identity()
        else:
            raise ValueError(f"Unknown output_activation: {output_activation}")

    # ---------------- parameter injection ----------------

    def compute_parameter_bias(self, z, wavelength, pitch):
        """Three scalars -> one (B, C, 1, 1) bias added at the bottleneck."""
        return (self.embed_distance(self.norm_distance(z))
                + self.embed_wavelength(self.norm_wavelength(wavelength))
                + self.embed_pitch(self.norm_pitch(pitch)))

    # ---------------- forward ----------------

    @staticmethod
    def _batch_scalar(value, default, batch, device):
        if value is None:
            value = default
        if not torch.is_tensor(value):
            value = torch.tensor([value] * batch, dtype=torch.float32,
                                 device=device)
        value = value.reshape(-1).to(dtype=torch.float32, device=device)
        if value.numel() == 1 and batch > 1:
            value = value.expand(batch)
        if value.numel() != batch:
            raise ValueError(
                f"expected one scalar per batch item ({batch}), "
                f"got {value.numel()}")
        return value

    def forward(self, x, wavelength=None, z=None, pitch=None, return_aux=False):
        if x.dim() == 5:
            x = x.view(x.size(0), -1, x.size(-2), x.size(-1))
        if torch.is_complex(x):
            x = x.abs()
        amplitude = x.to(dtype=torch.float32)
        batch = amplitude.shape[0]
        device = amplitude.device

        z = self._batch_scalar(z, 205e-3, batch, device)
        wavelength = self._batch_scalar(wavelength, 532e-9, batch, device)
        pitch = self._batch_scalar(pitch, self.pitch_range[0], batch, device)

        bias = self.compute_parameter_bias(z, wavelength, pitch)

        target_shape = amplitude.shape[-2:]
        if self.pad_to_divisible:
            amplitude, pad_offsets = self._pad_to_divisible(amplitude)
        else:
            pad_offsets = None

        out = self.unet(amplitude, parameter_bias=bias)

        if pad_offsets is not None:
            out = self._crop_padded(out, target_shape, pad_offsets)

        phase = self.output_activation(out)

        if return_aux:
            return phase, phase
        return phase

    # ---------------- padding helpers ----------------

    def _pad_to_divisible(self, x):
        """
        Pad so every level stays even for the nested HoloNet Unet.
        """
        multiple = self.divisible_by
        height, width = x.shape[-2:]
        pad_h = (multiple - height % multiple) % multiple
        pad_w = (multiple - width % multiple) % multiple
        if pad_h == 0 and (height // multiple) % 2 == 1:
            pad_h = multiple
        if pad_w == 0 and (width // multiple) % 2 == 1:
            pad_w = multiple
        if pad_h == 0 and pad_w == 0:
            return x, None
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

    # ---------------- description ----------------

    def describe(self):
        lines = [
            "=" * 66,
            "HoloNet single-U-Net backbone with depth embedding (real-valued)",
            "=" * 66,
            f"unet_style   : {self.unet_style}",
            f"unet_backend : {self.unet_backend}",
            f"HoloNet Unet : num_features_init={self.num_features_init}, "
            f"num_down={self.num_down}, max_features={self.max_features}, "
            f"level channels={self.unet.level_channels}, "
            f"stride={self.down_stride}",
            f"bottleneck channels: {self.bottleneck_channels}",
            f"fuse_mode: {self.fuse_mode}",
            "conditions: distance / wavelength / pitch",
            f"output activation: {type(self.output_activation).__name__}",
            f"injection params: {self.injection_parameters():,}",
            f"total trainable params: {count_parameters(self):,}",
            "=" * 66,
        ]
        return "\n".join(lines)

    def injection_parameters(self):
        return sum(count_parameters(module) for module in (
            self.embed_distance, self.embed_wavelength, self.embed_pitch))

    @staticmethod
    def build_unet_only(**kwargs):
        return build_holonet_unet(**kwargs)


RyuHoloNet = DepthEmbeddedPhaseOnlyUnet


def load_weights_auto(net, path, verbose=True):
    """Load nested weights or migrate the legacy unfolded keys by renaming only."""
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    expected = set(net.state_dict())
    if set(state) == expected:
        source_layout = "official nested"
    else:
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

    net = DepthEmbeddedPhaseOnlyUnet(
        in_channels=1, num_features_init=8, num_down=4,
        max_features=128, fuse_mode="sum").eval()
    print(net.describe())

    amp = torch.rand(2, 1, 64, 128)
    z = torch.tensor([190e-3, 215e-3])
    wl = torch.tensor([473e-9, 660e-9])
    pt = torch.tensor([3.6e-6, 3.74e-6])
    with torch.no_grad():
        phase = net(amp, wavelength=wl, z=z, pitch=pt)
    print(f"forward out: {tuple(phase.shape)}, "
          f"finite={bool(torch.isfinite(phase).all())}")
    assert phase.shape == (2, 1, 64, 128)
    assert torch.isfinite(phase).all()
    print("\nOK")
