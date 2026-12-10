import math

import torch
from torch import nn
import torch.nn.functional as F
import torch.fft as fft

from complexPyTorch.complexFunctions import complex_relu
from complexPyTorch.complexLayers import ComplexConv2d, ComplexReLU

class ComplexPixelShuffle(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)

    def forward(self, x):
        x_real = self.pixel_shuffle(x.real)
        x_imag = self.pixel_shuffle(x.imag)
        return torch.complex(x_real, x_imag)


class ComplexDepthwiseConv2d(nn.Module):
    def __init__(self, channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = ComplexConv2d(channels, channels, kernel_size, stride=stride, padding=padding, groups=channels)

    def forward(self, x):
        return self.conv(x)


class ComplexPointwiseConv2d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = ComplexConv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class CDown(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.depthwise_conv = ComplexDepthwiseConv2d(in_channels, kernel_size=3, stride=2, padding=1)
        self.pointwise_conv = ComplexPointwiseConv2d(in_channels, out_channels)

    def forward(self, x):
        x = complex_relu(self.depthwise_conv(x))
        return complex_relu(self.pointwise_conv(x))


class CUp(nn.Module):
    def __init__(self, in_channels, out_channels, upscale_factor=2):
        super().__init__()
        expanded_channels = out_channels * (upscale_factor ** 2)
        self.conv = ComplexConv2d(in_channels, expanded_channels, kernel_size=3, padding=1)
        self.pixel_shuffle = ComplexPixelShuffle(upscale_factor)

    def forward(self, x, target_size=None):
        x = self.conv(x)
        x_upsampled = self.pixel_shuffle(x)

        if target_size is not None and x_upsampled.shape[-2:] != target_size:
            x_real = F.interpolate(x_upsampled.real, size=target_size, mode='bilinear', align_corners=False)
            x_imag = F.interpolate(x_upsampled.imag, size=target_size, mode='bilinear', align_corners=False)
            x_upsampled = torch.complex(x_real, x_imag)

        return complex_relu(x_upsampled)


class ComplexSigmoid(nn.Module):
    def forward(self, x):
        real_part, imag_part = x.real, x.imag
        magnitude = torch.sqrt(real_part ** 2 + imag_part ** 2)
        sigmoid_magnitude = 1.0 / (1.0 + torch.exp(-magnitude))
        return torch.complex(sigmoid_magnitude * torch.cos(imag_part), sigmoid_magnitude * torch.sin(imag_part))


class AttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = ComplexConv2d(in_channels, in_channels // 2, 1)
        self.conv2 = ComplexConv2d(in_channels // 2, in_channels, 1)
        self.sigmoid = ComplexSigmoid()

    def forward(self, x):
        att = complex_relu(self.conv1(x))
        att = self.sigmoid(self.conv2(att))
        return x * att


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ComplexConv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = ComplexConv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        return complex_relu(self.conv2(complex_relu(self.conv1(x))) + x)


class MultiScaleBlock(nn.Module):
    def __init__(self, in_channels, out_channels_per_branch=16):
        super().__init__()

        def branch_seq(repeats):
            layers = []
            for i in range(repeats):
                in_c = in_channels if i == 0 else out_channels_per_branch
                layers.extend([
                    ComplexConv2d(in_c, out_channels_per_branch, kernel_size=3, padding=1),
                    ComplexReLU(),
                ])
            return nn.Sequential(*layers)

        self.branch1 = branch_seq(1)
        self.branch2 = branch_seq(2)
        self.branch3 = branch_seq(3)
        self.branch4 = branch_seq(4)

    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], dim=1)


class ASMFilter(nn.Module):
    """Analytic angular-spectrum transfer function (no trainable parameters).
    """

    def __init__(self, channels, pitch, downsample_factor=8):
        super().__init__()
        self.channels = channels
        self.downsample_factor = downsample_factor
        self.pitch = pitch * downsample_factor
        self._grid_cache = {}

    def _get_frequency_grid(self, height, width, device, pitch):
        """Centered frequency grid, cached per size and pitch.
        """
        key = (height, width, str(device), pitch)
        if key not in self._grid_cache:
            fy = fft.fftshift(fft.fftfreq(height, d=pitch, device=device))
            fx = fft.fftshift(fft.fftfreq(width, d=pitch, device=device))
            fy, fx = torch.meshgrid(fy, fx, indexing="ij")
            self._grid_cache[key] = (fx.float(), fy.float())
        return self._grid_cache[key]

    def forward(self, z, wavelength, height, width, device, pitch=None):

        # feature-map pitch = input pitch x downsample factor
        if pitch is None:
            pitch = self.pitch
        elif torch.is_tensor(pitch):
            pitch = float(pitch.detach().reshape(-1)[0].item()) * self.downsample_factor
        else:
            pitch = float(pitch) * self.downsample_factor

        z = z.reshape(-1, 1, 1).to(device=device, dtype=torch.float32)
        wavelength = wavelength.reshape(-1, 1, 1).to(device=device, dtype=torch.float32)
        fx, fy = self._get_frequency_grid(height, width, device, pitch)
        fx = fx.unsqueeze(0)
        fy = fy.unsqueeze(0)

        q = (wavelength * fx) ** 2 + (wavelength * fy) ** 2
        spectrum = 1.0 - (wavelength * fx) ** 2 - (wavelength * fy) ** 2
        propagating = spectrum >= 0.0
        root = torch.sqrt(torch.clamp(spectrum, min=0.0))


        # full ASM times gamma: exp(j*k*z*(sqrt(1-q)-1)), gamma = exp(-j*2*pi*z/lambda)

        # sqrt(1-q)-1 = -q/(1+sqrt(1-q)) avoids cancellation in the large phase
        relative = torch.where(propagating, -q / (1.0 + root), root - 1.0)
        kz = (2.0 * math.pi / wavelength) * z  # phase of gamma
        phase = kz * relative

        h_filter = torch.complex(torch.cos(phase), torch.sin(phase))

        # fft2 puts DC at the corner; shift the centered grid first
        h_filter = fft.ifftshift(h_filter, dim=(-2, -1))
        return h_filter.unsqueeze(1).expand(-1, self.channels, -1, -1)


class ASMFrequencyBlock(nn.Module):
    """FFT -> ASM filter -> IFFT -> complex conv fusion.
    """

    def __init__(self, channels, pitch, downsample_factor=8):
        super().__init__()
        self.direct_filter = ASMFilter(
            channels=channels,
            pitch=pitch,
            downsample_factor=downsample_factor,
        )
        self.fusion = ComplexConv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x, z, wavelength, pitch=None):
        x_freq = fft.fft2(x, dim=(-2, -1), norm="ortho")
        height, width = x.shape[-2:]
        h_filter = self.direct_filter(
            z,
            wavelength,
            height,
            width,
            x.device,
            pitch=pitch,
        )
        x_freq = x_freq * h_filter
        x = fft.ifft2(x_freq, dim=(-2, -1), norm="ortho")
        return complex_relu(self.fusion(x))


class PropagationStage(nn.Module):
    """Re-apply the same propagation operator at a decoder scale (no parameters).
    """

    def __init__(self, channels, pitch, downsample_factor):
        super().__init__()
        self.channels = channels
        self.downsample_factor = downsample_factor
        self.direct_filter = ASMFilter(
            channels=channels,
            pitch=pitch,
            downsample_factor=downsample_factor,
        )

    def forward(self, x, z, wavelength, pitch=None):
        height, width = x.shape[-2:]
        h_filter = self.direct_filter(
            z,
            wavelength,
            height,
            width,
            x.device,
            pitch=pitch,
        )
        x_freq = fft.fft2(x, dim=(-2, -1), norm="ortho")
        x_freq = x_freq * h_filter
        return fft.ifft2(x_freq, dim=(-2, -1), norm="ortho")


class MainNet(nn.Module):
    """U-Net + bottleneck ASM propagation + multi-scale decoder propagation.
    """

    def __init__(
        self,
        in_channels=1,
        pitch=3.6e-6,
        extra_scales=(4, 2),
    ):
        super().__init__()
        self.pitch = pitch
        self.down1 = CDown(in_channels, 16)
        self.down2 = CDown(16, 32)
        self.down3 = CDown(32, 64)

        self.bottom_block = ASMFrequencyBlock(
            channels=64,
            pitch=pitch,
            downsample_factor=8,
        )

        self.msb = MultiScaleBlock(64, out_channels_per_branch=16)
        self.up3 = CUp(64, 32)
        self.fusion3_layer = ComplexConv2d(32 + 32, 32, kernel_size=3, padding=1)
        self.up2 = CUp(32, 16)
        self.fusion2_layer = ComplexConv2d(16 + 16, 16, kernel_size=3, padding=1)
        self.out_conv = nn.Sequential(
            ComplexConv2d(16, 1 * (2 ** 2), kernel_size=3, padding=1),
            ComplexPixelShuffle(upscale_factor=2),
        )
        self.attention1 = AttentionBlock(32)
        self.attention2 = AttentionBlock(16)
        self.residual1 = ResidualBlock(32)
        self.residual2 = ResidualBlock(16)


        # extra scales: 4 -> 1/4, 2 -> 1/2; () disables them (0 parameters)
        self.extra_scales = tuple(extra_scales)
        if 4 in self.extra_scales:
            self.stage_quarter = PropagationStage(
                channels=32,
                pitch=pitch,
                downsample_factor=4,
            )
        else:
            self.stage_quarter = None
        if 2 in self.extra_scales:
            self.stage_half = PropagationStage(
                channels=16,
                pitch=pitch,
                downsample_factor=2,
            )
        else:
            self.stage_half = None

    def forward(self, x, wavelength, z, pitch=None):
        if x.dim() == 5:
            x = x.view(x.size(0), -1, x.size(-2), x.size(-1))
        batch = x.shape[0]
        if not isinstance(wavelength, torch.Tensor):
            wavelength = torch.tensor(
                [wavelength] * batch, dtype=torch.float32, device=x.device
            )
        if not isinstance(z, torch.Tensor):
            z = torch.tensor(
                [z] * batch, dtype=torch.float32, device=x.device
            )
        wavelength = wavelength.view(batch).to(dtype=torch.float32, device=x.device)
        z = z.view(batch).to(dtype=torch.float32, device=x.device)

        x1 = self.down1(x)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x3_fused = self.bottom_block(x3, z, wavelength, pitch=pitch)
        x3_fused = self.msb(x3_fused)

        up_x3 = self.up3(x3_fused)
        concat_3 = torch.cat([up_x3, x2], dim=1)
        fused_3 = complex_relu(self.fusion3_layer(concat_3))

        # propagate again at 1/4 scale
        if self.stage_quarter is not None:
            fused_3 = self.stage_quarter(fused_3, z, wavelength, pitch=pitch)
        fused_3 = self.residual1(fused_3)
        fused_3 = self.attention1(fused_3)

        up_x2 = self.up2(fused_3)
        concat_2 = torch.cat([up_x2, x1], dim=1)
        fused_2 = complex_relu(self.fusion2_layer(concat_2))

        # propagate again at 1/2 scale (last before the output phase)
        if self.stage_half is not None:
            fused_2 = self.stage_half(fused_2, z, wavelength, pitch=pitch)
        fused_2 = self.residual2(fused_2)
        fused_2 = self.attention2(fused_2)
        out = self.out_conv(fused_2)
        return torch.atan2(out.imag, out.real)
