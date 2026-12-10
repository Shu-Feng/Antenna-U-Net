"""Encoder-decoder backbone for the Net-B cascade.

The block layout follows HoloNet, with the channel schedule and the
downsampling stride exposed as arguments.
"""

import torch
import torch.nn as nn


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class Conv2dSame(nn.Module):
    """3x3 convolution with reflection padding that keeps the spatial size."""

    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.ReflectionPad2d(pad),
            nn.Conv2d(in_channels, out_channels, kernel_size, bias=bias, stride=1),
        )

    def forward(self, x):
        return self.net(x)


class DownBlock(nn.Module):
    """Optional 3x3 prep conv followed by a stride-s convolution."""

    def __init__(self, in_channels, out_channels, norm=nn.BatchNorm2d,
                 stride=2, use_dropout=False, dropout_prob=0.1):
        super().__init__()
        bias = norm is None

        net = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=3,
                      padding=0, stride=1, bias=bias),
            nn.ReLU(True),
        ]
        if norm is not None:
            net.append(norm(in_channels, affine=True))
        if use_dropout:
            net.append(nn.Dropout2d(dropout_prob, False))

        pad = stride // 2
        kernel = stride + 2 * pad
        net += [
            nn.ReflectionPad2d(pad),
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel,
                      padding=0, stride=stride, bias=bias),
            nn.ReLU(True),
        ]
        if norm is not None:
            net.append(norm(out_channels, affine=True))
        if use_dropout:
            net.append(nn.Dropout2d(dropout_prob, False))

        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x)


class UpBlock(nn.Module):
    """Stride-matched transposed convolution with an optional post conv."""

    def __init__(self, in_channels, out_channels, norm=nn.BatchNorm2d,
                 stride=2, post_conv=True, use_dropout=False, dropout_prob=0.1):
        super().__init__()
        bias = norm is None

        pad = stride // 2
        kernel = stride + 2 * pad
        net = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=kernel,
                               stride=stride, padding=pad, bias=bias),
            nn.ReLU(True),
        ]
        if norm is not None:
            net.append(norm(out_channels, affine=True))
        if use_dropout:
            net.append(nn.Dropout2d(dropout_prob, False))

        if post_conv:
            net += [
                Conv2dSame(out_channels, out_channels, kernel_size=3, bias=bias),
                nn.ReLU(True),
            ]
            if norm is not None:
                net.append(norm(out_channels, affine=True))
            if use_dropout:
                net.append(nn.Dropout2d(dropout_prob, False))

        self.net = nn.Sequential(*net)

    def forward(self, x, skipped=None):
        if skipped is not None:
            return self.net(torch.cat([skipped, x], dim=1))
        return self.net(x)


class HoloNetUnet(nn.Module):
    """U-Net with an explicit encoder/decoder so the bottleneck is reachable."""

    def __init__(self, in_channels=1, out_channels=1,
                 num_features_init=16, num_down=4, max_features=256,
                 channel_schedule=None, down_stride=4,
                 upsampling_mode="transpose", norm=nn.BatchNorm2d,
                 outermost_linear=True, center_norm=None,
                 use_dropout=False, dropout_prob=0.1):
        super().__init__()
        assert num_down > 0, "num_down must be positive"
        if upsampling_mode != "transpose":
            raise ValueError("only upsampling_mode='transpose' is supported")

        self.num_down = num_down
        self.num_features_init = num_features_init
        self.max_features = max_features
        self.down_stride = down_stride

        if channel_schedule is None:
            self.level_channels = [
                min(2 ** k * num_features_init, max_features)
                for k in range(num_down)
            ]
            self.center_channels = self.level_channels[-1]
        else:
            schedule = [int(value) for value in channel_schedule]
            if len(schedule) != num_down + 1:
                raise ValueError("channel_schedule needs num_down + 1 entries")
            if schedule[0] != num_features_init:
                raise ValueError("channel_schedule[0] must equal num_features_init")
            self.level_channels = schedule[:-1]
            self.center_channels = schedule[-1]

        in_layer = [Conv2dSame(in_channels, num_features_init, kernel_size=3,
                               bias=norm is None)]
        if norm is not None:
            in_layer.append(norm(num_features_init, affine=True))
        in_layer.append(nn.LeakyReLU(0.2, True))
        if use_dropout:
            in_layer.append(nn.Dropout2d(dropout_prob))
        self.in_layer = nn.Sequential(*in_layer)

        self.down_blocks = nn.ModuleList([
            DownBlock(self.level_channels[k], self.level_channels[k + 1],
                      norm=norm, stride=down_stride,
                      use_dropout=use_dropout, dropout_prob=dropout_prob)
            for k in range(num_down - 1)
        ])

        self.center_down = DownBlock(self.center_channels, self.center_channels,
                                     norm=center_norm, stride=down_stride,
                                     use_dropout=use_dropout,
                                     dropout_prob=dropout_prob)
        self.center_up = UpBlock(self.center_channels, self.center_channels,
                                 norm=center_norm, stride=down_stride,
                                 use_dropout=use_dropout,
                                 dropout_prob=dropout_prob)

        self.up_blocks = nn.ModuleList([
            UpBlock(2 * self.level_channels[k + 1], self.level_channels[k],
                    norm=norm, stride=down_stride,
                    use_dropout=use_dropout, dropout_prob=dropout_prob)
            for k in range(num_down - 2, -1, -1)
        ])

        out_layer = [Conv2dSame(2 * num_features_init, out_channels,
                                kernel_size=3,
                                bias=outermost_linear or (norm is None))]
        if not outermost_linear:
            if norm is not None:
                out_layer.append(norm(out_channels, affine=True))
            out_layer.append(nn.ReLU(True))
            if use_dropout:
                out_layer.append(nn.Dropout2d(dropout_prob))
        self.out_layer = nn.Sequential(*out_layer)

    def encode_to_bottleneck(self, x):
        """Return the bottleneck tensor and the skip tensors."""
        h = self.in_layer(x)
        skips = [h]
        for down in self.down_blocks:
            h = down(h)
            skips.append(h)
        return self.center_down(h), skips

    def decode_from_bottleneck(self, bottleneck, skips):
        h = self.center_up(bottleneck)
        h = torch.cat([skips[-1], h], dim=1)
        for up, skip in zip(self.up_blocks, reversed(skips[:-1])):
            h = up(h)
            h = torch.cat([skip, h], dim=1)
        return self.out_layer(h)

    def forward(self, x, parameter_bias=None):
        bottleneck, skips = self.encode_to_bottleneck(x)
        if parameter_bias is not None:
            bottleneck = bottleneck + parameter_bias
        return self.decode_from_bottleneck(bottleneck, skips)


def build_holonet_unet(**kwargs):
    return HoloNetUnet(**kwargs)
