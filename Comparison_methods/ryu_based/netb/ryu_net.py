"""Net-B cascade: initial phase -> propagation to the SLM plane -> final phase."""

import math

import torch
import torch.nn as nn

from depth_embedding import DepthEmbeddingBlock, ScalarNormalizer
from holonet_unet import build_holonet_unet, count_parameters
from propagation import propagate_reconstruct

DEFAULT_DISTANCE_RANGE = (180e-3, 230e-3)
DEFAULT_WAVELENGTH_RANGE = (473e-9, 660e-9)
DEFAULT_PITCH_RANGE = (3.6e-6, 3.74e-6)
DEFAULT_WAVELENGTH = 532e-9
DEFAULT_PITCH = 3.6e-6


class HoloNetSubnetwork(nn.Module):
    """One encoder-decoder subnetwork with three embedding blocks at its bottleneck."""

    def __init__(self, in_channels, out_channels=1,
                 distance_range=DEFAULT_DISTANCE_RANGE,
                 wavelength_range=DEFAULT_WAVELENGTH_RANGE,
                 pitch_range=DEFAULT_PITCH_RANGE,
                 **unet_kwargs):
        super().__init__()
        self.unet = build_holonet_unet(
            **unet_kwargs, in_channels=in_channels, out_channels=out_channels)
        self.bottleneck_channels = self.unet.center_channels

        self.norm_distance = ScalarNormalizer(*distance_range)
        self.norm_wavelength = ScalarNormalizer(*wavelength_range)
        self.norm_pitch = ScalarNormalizer(*pitch_range)

        self.embed_distance = DepthEmbeddingBlock(
            self.bottleneck_channels, hidden=256, num_layers=3)
        self.embed_wavelength = DepthEmbeddingBlock(
            self.bottleneck_channels, hidden=256, num_layers=3)
        self.embed_pitch = DepthEmbeddingBlock(
            self.bottleneck_channels, hidden=256, num_layers=3)

        self.output_activation = nn.Hardtanh(-math.pi, math.pi)

    def compute_bias(self, z, wavelength, pitch):
        """Three scalars -> one (B, C, 1, 1) bias added at the bottleneck."""
        return (self.embed_distance(self.norm_distance(z))
                + self.embed_wavelength(self.norm_wavelength(wavelength))
                + self.embed_pitch(self.norm_pitch(pitch)))

    def forward(self, x, z, wavelength, pitch):
        bias = self.compute_bias(z, wavelength, pitch)
        return self.output_activation(self.unet(x, parameter_bias=bias))


class RyuHoloNet(nn.Module):
    """Two-subnetwork HoloNet cascade conditioned on depth, wavelength and pitch."""

    def __init__(
        self,
        in_channels=1,
        num_features_init=16,
        num_down=4,
        max_features=256,
        down_stride=4,
        channel_schedule=(16, 128, 256, 256, 256),
        upsampling_mode="transpose",
        norm=nn.BatchNorm2d,
        outermost_linear=True,
        center_norm=None,
        distance_range=DEFAULT_DISTANCE_RANGE,
        wavelength_range=DEFAULT_WAVELENGTH_RANGE,
        pitch_range=DEFAULT_PITCH_RANGE,
        wavelength=DEFAULT_WAVELENGTH,
        pitch=DEFAULT_PITCH,
        propagation_backend="asm",
    ):
        super().__init__()
        self.num_down = num_down
        self.down_stride = down_stride
        self.divisible_by = down_stride ** num_down
        self.wavelength_default = float(wavelength)
        self.pitch_default = float(pitch)
        self.propagation_backend = propagation_backend
        self.distance_range = tuple(distance_range)
        self.wavelength_range = tuple(wavelength_range)
        self.pitch_range = tuple(pitch_range)

        common = dict(
            num_features_init=num_features_init,
            num_down=num_down,
            max_features=max_features,
            use_dropout=False,
            upsampling_mode=upsampling_mode,
            norm=norm,
            outermost_linear=outermost_linear,
            down_stride=down_stride,
            center_norm=center_norm,
            channel_schedule=channel_schedule,
            distance_range=distance_range,
            wavelength_range=wavelength_range,
            pitch_range=pitch_range,
        )
        self.initial_phase = HoloNetSubnetwork(
            in_channels=in_channels, out_channels=1, **common)
        self.final_phase = HoloNetSubnetwork(
            in_channels=2, out_channels=1, **common)

    def _propagate_to_slm(self, field, z, wavelength, pitch):
        propagated = [
            propagate_reconstruct(
                field[index:index + 1],
                z=-z[index],
                wavelength=wavelength[index],
                pitch=pitch[index],
                backend=self.propagation_backend,
            )
            for index in range(field.shape[0])
        ]
        return torch.cat(propagated, dim=0)

    def forward(self, x, wavelength=None, z=None, pitch=None, return_aux=False):
        if x.dim() == 5:
            x = x.reshape(x.size(0), -1, x.size(-2), x.size(-1))
        amplitude = x.abs() if torch.is_complex(x) else x.to(torch.float32)
        batch = amplitude.shape[0]
        device = amplitude.device

        def batch_scalar(value, default):
            if value is None:
                value = default
            if not torch.is_tensor(value):
                value = torch.tensor([value] * batch, dtype=torch.float32,
                                     device=device)
            value = value.reshape(-1).to(device=device, dtype=torch.float32)
            if value.numel() == 1 and batch > 1:
                value = value.expand(batch)
            if value.numel() != batch:
                raise ValueError(
                    f"expected one scalar per batch item, got {value.numel()}")
            return value

        z = batch_scalar(z, self.distance_range[0])
        wavelength = batch_scalar(wavelength, self.wavelength_default)
        pitch = batch_scalar(pitch, self.pitch_default)

        target_shape = amplitude.shape[-2:]
        amplitude, offsets = self._pad_to_divisible(amplitude)

        initial_phase = self.initial_phase(amplitude, z, wavelength, pitch)
        initial_field = torch.complex(
            amplitude * torch.cos(initial_phase),
            amplitude * torch.sin(initial_phase))

        slm_field = self._propagate_to_slm(initial_field, z, wavelength, pitch)
        slm_input = torch.cat(
            (torch.abs(slm_field), torch.angle(slm_field)), dim=1)
        phase = self.final_phase(slm_input, z, wavelength, pitch)

        if offsets is not None:
            phase = self._crop_padded(phase, target_shape, offsets)
        if return_aux:
            return phase, initial_phase
        return phase

    def _pad_to_divisible(self, x):
        multiple = self.divisible_by
        height, width = x.shape[-2:]
        pad_h = (multiple - height % multiple) % multiple
        pad_w = (multiple - width % multiple) % multiple
        if pad_h == 0 and pad_w == 0:
            return x, None
        left, right = pad_w // 2, pad_w - pad_w // 2
        top, bottom = pad_h // 2, pad_h - pad_h // 2
        padded = torch.nn.functional.pad(
            x, (left, right, top, bottom), mode="replicate")
        return padded, (left, top, height, width)

    @staticmethod
    def _crop_padded(x, target_shape, offsets):
        left, top, height, width = offsets
        return x[..., top:top + height, left:left + width]

    def describe(self):
        return "\n".join([
            "=" * 72,
            "Net-B cascade: HoloNet two-subnetwork cascade",
            "subnetwork 1: target amplitude -> initial phase",
            "subnetwork 2: SLM amplitude/phase -> final phase",
            f"channels={self.initial_phase.unet.level_channels}, "
            f"stride={self.down_stride}",
            "conditions: distance / wavelength / pitch",
            "embedding: three 1->256->256->256 blocks per subnetwork",
            f"propagation={self.propagation_backend}",
            f"embedding parameters: {self.injection_parameters():,}",
            f"total trainable parameters: {count_parameters(self):,}",
            "=" * 72,
        ])

    def injection_parameters(self):
        return sum(
            count_parameters(module)
            for subnetwork in (self.initial_phase, self.final_phase)
            for module in (subnetwork.embed_distance,
                           subnetwork.embed_wavelength,
                           subnetwork.embed_pitch)
        )


def load_weights(net, path, verbose=True):
    """Load a checkpoint, ignoring the duplicated keys older exports contain."""
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    expected = set(net.state_dict())
    dropped = [key for key in state if key not in expected]
    state = {key: value for key, value in state.items() if key in expected}
    net.load_state_dict(state, strict=True)

    if verbose:
        print(f"[load_weights] {path}: loaded {len(state)} tensors, "
              f"ignored {len(dropped)} alias keys")
    return dropped
