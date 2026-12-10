"""Parameter embedding: small MLPs that map scalar conditions to a channel bias."""

import torch
import torch.nn as nn


class ScalarNormalizer(nn.Module):
    """Linearly map a scalar to [-1, 1] over the configured training range."""

    def __init__(self, vmin, vmax):
        super().__init__()
        self.register_buffer("vmin", torch.tensor(float(vmin)))
        self.register_buffer("vmax", torch.tensor(float(vmax)))

    def forward(self, value):
        span = torch.clamp(self.vmax - self.vmin, min=1e-30)
        return 2.0 * (value - self.vmin) / span - 1.0


class DepthEmbeddingBlock(nn.Module):
    """Fully connected layers with ReLU, no bias, one scalar in and C out."""

    def __init__(self, out_channels, hidden=256, num_layers=3):
        super().__init__()
        assert num_layers >= 1, "num_layers must be >= 1"
        self.out_channels = out_channels

        dims = [1] + [hidden] * (num_layers - 1) + [out_channels]
        layers = []
        for index in range(num_layers):
            layers.append(nn.Linear(dims[index], dims[index + 1], bias=False))
            layers.append(nn.ReLU(inplace=True))
        self.mlp = nn.Sequential(*layers)

        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=1e-3)

    def forward(self, value):
        vector = self.mlp(value.reshape(-1, 1))
        return vector.reshape(-1, self.out_channels, 1, 1)


ParameterEmbeddingBlock = DepthEmbeddingBlock
