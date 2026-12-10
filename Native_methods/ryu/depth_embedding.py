r"""
Ryu 2022 的「参数补丁」—— 深度 embedding 模块（实值版）。

==============================================================================
它在整个方案里的位置
==============================================================================
Ryu 的论文写法是「HoloNet 的 encoder/decoder 结构 + depth embedding block」：

    "The proposed network consists of an encoder, a decoder, and a depth
     embedding block. The structures of the encoder and the decoder refer
     to HoloNet [18]"
    "The encoder and the decoder refer to HoloNet [18], but we set strides
     to 4, initially 2."

所以本文件的模块就是那个「补丁」：把若干标量参数映射成瓶颈上的逐通道偏置。
补丁的**数值语义**是固定的（瓶颈加 (B,C,1,1) 偏置），
换挂载机制（forward_pre_hook / 展开 / 子类）不改变任何数字 —— 见 holonet_unet.py。
"""

import torch
import torch.nn as nn


class ScalarNormalizer(nn.Module):
    """把标量参数线性映射到 [-1, 1]。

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
    """Ryu 2022 的 depth embedding block（实值版）。

    原论文 §II.A 原文：
        "the block is a sequence of a fully connected layer and a rectified
         linear unit. Each fully connected layer has 256 nodes, and the size
         of the depth embedding vector is repeated to 4 x 4 x 256 before it
         is added to the hologram latent vector whose size is 4 x 4 x 256."

    论文报告该模块参数量为 131,328。按 3 层全连接 1 -> 256 -> 256 -> 256 反推：
        带 bias：512 + 65,792 + 65,792 = 132,096   （不符）
        无 bias：256 + 65,536 + 65,536 = 131,328   （完全吻合）
    因此采用「无 bias」的全连接。

    注意 out_channels 与论文不同：
        论文里 hologram latent vector 是 4x4x256，所以输出 256 维刚好够；
        本实现 4K 下瓶颈通道数 = min(2^(num_down-1) * nf0, max_channels)，
        默认 nf0=8 / num_down=4 / max=128 时为 64，因此最后一层输出 64 维，
        reshape 成 (B, 64, 1, 1) 广播相加 —— 同一通道内所有空间位置共享同一偏置。
    这是「架构角色一致、维度随骨架走」的必要适配，不是机制改变。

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

        # 论文未给初始化细节。用很小的方差初始化，使训练初期注入的偏置接近 0，
        # 不至于一上来就破坏瓶颈特征。
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=1e-3)

    def forward(self, value):
        """value: (B,) 已归一化的标量 -> (B, C, 1, 1) 偏置。"""
        vector = self.mlp(value.reshape(-1, 1))
        return vector.reshape(-1, self.out_channels, 1, 1)


# 旧名兼容（check.py 等处的注释与早期代码用的是这个名字）
ParameterEmbeddingBlock = DepthEmbeddingBlock


if __name__ == "__main__":
    print("=" * 70)
    print("depth_embedding.py 自检")
    print("=" * 70)

    # [1] Ryu 论文报告的参数量反推
    block = DepthEmbeddingBlock(out_channels=256, hidden=256, num_layers=3)
    n = sum(p.numel() for p in block.parameters() if p.requires_grad)
    print(f"DepthEmbeddingBlock(256, 256, 3) 参数量 = {n:,}")
    print(f"Ryu 论文报告                            = 131,328")
    assert n == 131328, f"应为 131,328，实际 {n:,}"
    print("→ 与论文报告值完全吻合（印证「无 bias」推断）")

    # [2] 形状与归一化范围
    norm = ScalarNormalizer(180e-3, 230e-3)
    z = torch.tensor([180e-3, 205e-3, 230e-3])
    print(f"\nScalarNormalizer 端点映射: {[round(v, 6) for v in norm(z).tolist()]}")
    assert abs(norm(z)[0].item() + 1.0) < 1e-6
    assert abs(norm(z)[2].item() - 1.0) < 1e-6

    # [3] 输出形状 + 广播后确实逐通道调制
    for channels in (64, 128, 256):
        b = DepthEmbeddingBlock(channels, 256, 3)
        out = b(norm(z))
        assert out.shape == (3, channels, 1, 1), out.shape
        spread = out.std(dim=0).mean().item()
        print(f"  out_channels={channels:>3} -> {tuple(out.shape)}, "
              f"样本间逐通道标准差={spread:.3e}（>0 表示确实按参数调制）")
        assert spread > 0.0

    print("\nOK")
