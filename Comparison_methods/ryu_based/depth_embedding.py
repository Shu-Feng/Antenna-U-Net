"""
==============================================================================
==============================================================================
"The proposed network consists of an encoder, a decoder, and a depth
embedding block. The structures of the encoder and the decoder refer
to HoloNet [18]"
"The encoder and the decoder refer to HoloNet [18], but we set strides
to 4, initially 2."
"""

import torch
import torch.nn as nn


class ScalarNormalizer(nn.Module):
    """
    The distance is represented in meters and normalized over the configured
    training range before entering the fully connected layers.
    """

    def __init__(self, vmin, vmax):
        super().__init__()
        self.register_buffer("vmin", torch.tensor(float(vmin)))
        self.register_buffer("vmax", torch.tensor(float(vmax)))

    def forward(self, value):
        span = torch.clamp(self.vmax - self.vmin, min=1e-30)
        return 2.0 * (value - self.vmin) / span - 1.0


class DepthEmbeddingBlock(nn.Module):
    """
    "the block is a sequence of a fully connected layer and a rectified
    linear unit. Each fully connected layer has 256 nodes, and the size
    of the depth embedding vector is repeated to 4 x 4 x 256 before it
    is added to the hologram latent vector whose size is 4 x 4 x 256."
    The model uses one block for its single scalar condition, target depth.
    """

    def __init__(self, out_channels, hidden=256, num_layers=3):
        super().__init__()
        assert num_layers >= 1, "num_layers must be >= 1."
        self.out_channels = out_channels

        dims = [1] + [hidden] * (num_layers - 1) + [out_channels]
        layers = []
        for index in range(num_layers):
            layers.append(nn.Linear(dims[index], dims[index + 1], bias=False))
            if index < num_layers - 1:
                layers.append(nn.ReLU(inplace=True))
        self.mlp = nn.Sequential(*layers)

        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=1e-3)

    def forward(self, value):
        vector = self.mlp(value.reshape(-1, 1))
        return vector.reshape(-1, self.out_channels, 1, 1)


ParameterEmbeddingBlock = DepthEmbeddingBlock


if __name__ == "__main__":
    print("=" * 70)
    print("depth_embedding.py self-check")
    print("=" * 70)

    block = DepthEmbeddingBlock(out_channels=256, hidden=256, num_layers=3)
    n = sum(p.numel() for p in block.parameters() if p.requires_grad)
    print(f"DepthEmbeddingBlock(256, 256, 3) params = {n:,}")
    print(f"reference value                         = 131,328")
    assert n == 131328, f"expected 131,328, got {n:,}"
    print("-> matches the paper value (confirms the no-bias assumption)")

    norm = ScalarNormalizer(180e-3, 230e-3)
    z = torch.tensor([180e-3, 205e-3, 230e-3])
    print(f"\nScalarNormalizer endpoint mapping: {[round(v, 6) for v in norm(z).tolist()]}")
    assert abs(norm(z)[0].item() + 1.0) < 1e-6
    assert abs(norm(z)[2].item() - 1.0) < 1e-6

    for channels in (64, 128, 256):
        b = DepthEmbeddingBlock(channels, 256, 3)
        out = b(norm(z))
        assert out.shape == (3, channels, 1, 1), out.shape
        spread = out.std(dim=0).mean().item()
        print(f"  out_channels={channels:>3} -> {tuple(out.shape)}, "
              f"per-channel std across samples={spread:.3e} (>0 means parameter modulation)")
        assert spread > 0.0

    print("\nOK")
