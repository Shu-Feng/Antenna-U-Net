r"""
重建传播算子的唯一来源 —— ASM 带限 与 Fresnel 的可切换实现

================================================================================
为什么需要这个文件（回答"Ryu 的衍射传播用的是哪个"）
================================================================================

【先分清两个不同的问题】
  (Q1) HoloNet **官方代码**用的传播算子是什么？      → ASM（唯一实现）
  (Q2) Ryu 2022 **论文**写的传播模型是什么？          → Fresnel（原文方程给出）

两者答案**不一样**，不要混为一谈。下面分别摆证据。

--------------------------------------------------------------------------------
(Q1) HoloNet 官方仓库：只有 ASM，没有 Fresnel 实现
--------------------------------------------------------------------------------
在 HoloNet 官方源码中全仓 grep "fresnel"（不分大小写），
只有 4 处命中，**全部是 docstring / 注释，没有一行实现代码**：

    holonet.py:50               'fresnel': propagation_fresnel). Default ASM.   ← docstring
    propagation_model.py:219    同上                                            ← docstring
    utils/utils.py:347          prop_model: 'ASM', 'MODEL', 'fresnel', ...     ← docstring
    algorithms.py:37            ex) 'ASM', 'fresnel', 'model'                  ← docstring

而且：
  · 全仓 `def propagation_fresnel` → **0 命中**（这个函数根本不存在）；
  · `holonet.py:113-116` 的分发只认 'ASM'，且 else 分支**连 raise 都漏了**
    （只凭空构造一个 ValueError 实例然后丢掉，self.prop 未定义 → 后面 AttributeError）。
    → 传 proptype='fresnel' 在官方代码里**直接不可用**；
  · `utils/utils.py:357-369` 的 propagate_field 同样没有 fresnel 分支，
    传 'fresnel' 会落到 `raise ValueError('Unexpected prop_model value')`；
  · `propagation_ASM.py` 里搜 fresnel → **0 命中**，
    只有 propagation_ASM / _zernike / _zernike_fourier 三个 ASM 变体；
  · HoloNet.forward 里 `self.prop = propagation_ASM`（holonet.py:113-114, 176-179）。
→ 结论：**HoloNet 官方 = ASM**，docstring 里的 'fresnel' 是过期描述。

--------------------------------------------------------------------------------
(Q2) Ryu 2022 论文：白纸黑字写的是 Fresnel（无源码，只能依据原文）
--------------------------------------------------------------------------------
Ryu 2022 (IEEE Photonics J. 14(2), 8821807) **没有公开源码**，所以只能按论文判断。
原文第一节末尾（Reconstruction 段）写道：

    "At the reconstruction step, we use the **Fresnel diffraction model** to
     propagate from an origin plane to a destination plane:
        U2 = F⁻¹{ F{U1(x,y)} · H(fx,fy) }                                (1)
     ... and H is the transfer function given as:
        H(fx,fy) = exp( -jπλz (fx² + fy²) )                              (2)"

全文关键词计数（pypdf 抽全文，29,545 字符）：
    "Fresnel" 1 次（就是上面那句）、"ASM" **0** 次、"angular spectrum" **0** 次。
→ 结论：**Ryu 论文口径 = Fresnel 单次 FFT 传递函数**，与 (2) 式逐字对应。
   注意 (2) 式是**单次 FFT 的 TF 形式**，不是双 FFT 的卷积积分 ——
   本文件 propagate_fresnel 正是照这个形式实现的（见下方"关于 Fresnel 的补边"）。

【网络内传播的有无】（与传播模型是另一件事）
Ryu 原文："The proposed network consists of an encoder, a decoder, and a depth
embedding block. The structures of the encoder and the decoder refer to HoloNet."
→ 他只借了 HoloNet 的**结构**；网络内部**没有**传播算子，
  传播只出现在重建/损失环节（原文 Fig.4 的流程：网络出相位 → 数值重建 → 算误差）。
  HoloNet 完整模型自身倒是有网络内传播（ProcessAndPropagate 里的 prop(-d) +
  FinalPhaseOnlyUnet），但**本目录的定版没有采用那一段** —— 我们只取了 Unet 类。
  ⚠️ 所以引用时不要说"HoloNet 网络内有传播，所以 Ryu 也有" —— 两者不能互推。

【一句话回答两个问题】
  · Q1 HoloNet 官方：ASM。
  · Q2 Ryu 论文：Fresnel（式(2)），且**不是**沿用 HoloNet 的传播，是自己按论文写的。

本文件的立场：
    · "asm"     —— 主表口径。直接调用你 v11 的 `ASM_Band_limit`，
                   与 `train_11_v2_no_residual_no_mask.py` 里的调用**同一个函数、
                   同一套符号**（z 取负、bandlimit='limit'、cut='cut'）。
                   目的：让 baseline 与 v11 在同一个重建算子下比较。
    · "fresnel" —— Ryu 原文口径。Fresnel 近似的传递函数：
                       H(fx, fy) = exp(-j π λ z (fx² + fy²))
                   用与 ASM 相同的 FFT 约定与补边/裁剪实现。
                   目的：附录里回答"换成原作者的传播模型，结论是否依然成立"。

⚠️ 符号约定（务必与 v11 对齐，别搞反）
    v11 训练脚本：  recon = ASM_Band_limit(slm_complex, z=-z_value, ...)
    本文件的 "asm"：完全一样，z=-z_value
    "fresnel"     内的符号用的是同一套（正向传播取 -z），保证两者的"正负方向"一致，
                  否则两者的 PSNR 差异里会混进一个共轭镜像的伪差异。

⚠️ 关于 Fresnel 的补边
    Fresnel 近似的有效条件是近轴（z 远大于孔径），但在 4K/亚毫米 pitch 下，
    直接用单次 FFT 会有严重的混叠。因此这里采用**单次 FFT 的 Fresnel TF 形式**
    （与 ASM 共用同一套 2x 补边 + 裁剪流程），而不是"双 FFT 的 Fresnel 衍射积分"。
    这样做的好处是与 ASM 分支**只有传递函数不同**，其余流程逐行相同 ——
    差异可完全归因于"H 的表达式"，而不是"实现细节"。
    这是刻意的控制变量设计，写论文时在补充材料说明即可。
"""

import math

import torch

from ASM import ASM_Band_limit


# =====================================================================
# ASM 带限（= v11 口径）
# =====================================================================

def propagate_asm(u_in, z, wavelength, pitch, bandlimit="limit", cut="cut"):
    """与 v11 训练脚本完全相同的带限 ASM。

    u_in  : 复数张量 (H, W) 或 (B, C, H, W)
    z     : 传播距离（**调用方给符号**；v11 训练时传 -z_value）
    其余参数含义见 ASM.ASM_Band_limit
    """
    return ASM_Band_limit(
        uin=u_in,
        z=z,
        lamda=wavelength,
        pitch=pitch,
        bandlimit=bandlimit,
        cut=cut,
    )


# =====================================================================
# Fresnel 近似（= Ryu 2022 论文式(2) 口径）
# =====================================================================

def propagate_fresnel(u_in, z, wavelength, pitch, cut="cut"):
    """单次 FFT 的 Fresnel 传递函数传播。

        H(fx, fy) = exp(-j pi lambda z (fx^2 + fy^2))        ← Ryu 2022 式(2)

    与 propagate_asm 共用同一套频率网格定义、2x 补边与裁剪，
    保证两个分支**只有 H 的表达式不同**。

    ⚠️ 这个分支**不代表 HoloNet 官方**（官方只有 ASM，见文件头 Q1）。
       它代表的是 **Ryu 2022 论文自述的传播模型**，用于附录稳健性检查。

    u_in  : 复数张量 (H, W) 或 (B, C, H, W)
    z     : 传播距离（调用方给符号，与 ASM 一致）
    """
    if not isinstance(z, torch.Tensor):
        z = torch.tensor(z, dtype=torch.float32)
    if not isinstance(wavelength, torch.Tensor):
        wavelength = torch.tensor(wavelength, dtype=torch.float32)

    squeeze_back = False
    original_dim = u_in.dim()
    if original_dim == 2:
        u_in = u_in.unsqueeze(0).unsqueeze(0)
        squeeze_back = True
    elif original_dim == 3:
        # 3D 输入 (C, H, W) -> (1, C, H, W)，最后去掉 batch 维
        u_in = u_in.unsqueeze(0)
    elif original_dim != 4:
        raise ValueError(f"u_in 维度应为 2/3/4，实际 {original_dim}")

    batch, channels, height, width = u_in.shape
    height_padded, width_padded = height * 2, width * 2

    # 频率采样间隔（与 ASM.py 的定义严格一致：1 / (N_padded * pitch)）
    u0 = 1.0 / (width_padded * pitch)
    v0 = 1.0 / (height_padded * pitch)

    yy = torch.arange(-height_padded / 2, height_padded / 2, device=u_in.device)
    xx = torch.arange(-width_padded / 2, width_padded / 2, device=u_in.device)
    v, u = torch.meshgrid(yy * v0, xx * u0, indexing="ij")

    z_b = z.to(u_in.device).reshape(-1, 1, 1) if torch.is_tensor(z) \
        else torch.tensor(z, device=u_in.device).reshape(-1, 1, 1)
    lam_b = wavelength.to(u_in.device).reshape(-1, 1, 1) \
        if torch.is_tensor(wavelength) \
        else torch.tensor(wavelength, device=u_in.device).reshape(-1, 1, 1)
    if z_b.size(0) == 1:
        z_b = z_b.expand(batch, -1, -1)
    if lam_b.size(0) == 1:
        lam_b = lam_b.expand(batch, -1, -1)
    assert z_b.size(0) == batch and lam_b.size(0) == batch

    u = u.unsqueeze(0).unsqueeze(0)          # (1, 1, Hp, Wp)
    v = v.unsqueeze(0).unsqueeze(0)

    # ---- Fresnel 传递函数（与 ASM 的差别只在这一行） ----
    #
    # ⚠️ 一个很容易踩的广播坑：不要写成 exp(-j*pi*lam_b*z_b*(u**2+v**2))！
    #    lam_b 与 z_b 都是 (B, 1, 1)，两者相乘时 PyTorch 的广播规则会把
    #        (B, 1, 1) * (B, 1, 1)  ->  (B, B, 1)
    #    （第 0 维 B 与 B 无法对齐成同一维，于是补成两维各自展开）。
    #    结果 trans 变成 (B, B, Hp, Wp)，与 (B, C, Hp, Wp) 相乘后通道翻倍。
    #    正确做法：先把标量系数合并成 (B, 1, 1, 1)，再与 (1, 1, Hp, Wp) 相乘。
    coef = (lam_b * z_b).reshape(batch, 1, 1, 1)     # (B, 1, 1, 1)
    trans = torch.exp(-1j * math.pi * coef * (u ** 2 + v ** 2))
    # trans 形状 (B, 1, Hp, Wp)：由广播规则自然作用到每个通道，
    # **不要**手动 expand 到 (B, C, ...)。
    assert trans.shape == (batch, 1, height_padded, width_padded), trans.shape

    # ---- 以下补边 / FFT / 裁剪流程与 propagate_asm 逐行一致 ----
    padded = torch.zeros((batch, channels, height_padded, width_padded),
                         dtype=u_in.dtype, device=u_in.device)
    padded[
        :, :,
        height_padded // 2 - height // 2: height_padded // 2 + height // 2,
        width_padded // 2 - width // 2: width_padded // 2 + width // 2,
    ] = u_in

    fft_in = torch.fft.fftshift(
        torch.fft.fft2(torch.fft.fftshift(padded, dim=(-2, -1)), dim=(-2, -1)),
        dim=(-2, -1))
    propagated = torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.fftshift(fft_in * trans, dim=(-2, -1)),
                        dim=(-2, -1)),
        dim=(-2, -1))

    if cut == "cut":
        propagated = propagated[
            :, :,
            height_padded // 2 - height // 2: height_padded // 2 + height // 2,
            width_padded // 2 - width // 2: width_padded // 2 + width // 2,
        ]

    if squeeze_back:
        propagated = propagated.squeeze(0).squeeze(0)
    elif original_dim == 3:
        propagated = propagated.squeeze(0)
    return propagated


# =====================================================================
# 统一入口
# =====================================================================

# =====================================================================
# 形状对齐包装
# =====================================================================
# ⚠️ 一个容易踩的坑：ASM.py 的 ASM_Band_limit 末尾做了
#       propagated = propagated.unsqueeze(0).unsqueeze(0)
#    也就是**永远**返回 (1, 1, H, W)，且对输入维度毫无判断。
#    v11 训练时输入是 (H, W)，所以恰好对；但如果输入本来就是 (B, C, H, W)
#    （例如 CNN 训练里做 patch 或 batch>1），前导维度就会叠错。
#    这里做一个统一包装：记录输入形状，调用后按输入形状还原，
#    使 "asm" 与 "fresnel" 两个分支的**输出形状与输入形状严格一致**。


def _call_asm_with_shape_guard(u_in, z, wavelength, pitch):
    """形状守包装。

    ⚠️ ASM_Band_limit 的两个限制（都是它自己的实现约束，不是 bug）：
        ① 末尾固定 `propagated.unsqueeze(0).unsqueeze(0)` → 永远返回 (1,1,H,W)
        ② 内部用 `padded_field[h0:h1, w0:w1] = uin` 这种 **2D 索引**去写值，
           所以它**只接受 2D (H, W) 输入**，给 (B,C,H,W) 会直接报
           "the number of sizes provided (2) must be greater or equal to ..."。

    因此这里把"多 batch/多通道"拆成逐样本调用，再拼回原形状。
    v11 训练时输入本来就是 2D，走的就是最直接的那一条路径，
    **数值与 v11 逐位相同**（没有任何多余变换）。
    """
    original_shape = tuple(u_in.shape)
    height, width = original_shape[-2:]

    if len(original_shape) == 2:
        # 最常用路径（= v11 训练时的情形）：ASM_Band_limit 会返回 (1,1,H,W)，
        # 这里剥掉两个前导维还原成 (H, W)。**传播数值本身未被改动**。
        out = propagate_asm(u_in, z=z, wavelength=wavelength, pitch=pitch)
        return out.reshape(height, width)

    flat = u_in.reshape(-1, height, width)
    outputs = [
        propagate_asm(flat[index], z=z, wavelength=wavelength, pitch=pitch)
        .reshape(height, width)
        for index in range(flat.shape[0])
    ]
    return torch.stack(outputs, dim=0).reshape(original_shape)


_BACKENDS = {
    "asm": _call_asm_with_shape_guard,
    "fresnel": propagate_fresnel,
}


def get_propagation(backend):
    try:
        return _BACKENDS[backend]
    except KeyError:
        raise ValueError(
            f"未知 PROP_BACKEND: {backend!r}，可选 {sorted(_BACKENDS)}") from None


def propagate_reconstruct(u_in, z, wavelength, pitch, backend="asm"):
    """训练时的一致性入口。

    符号约定（与 v11 对齐）：调用方传的 z **就是** v11 里的 z_value，
    本函数内部统一取负号 —— 即 v11 的 `ASM_Band_limit(..., z=-z_value, ...)`。
    这样 "asm" 分支的输出与 v11 训练脚本逐位相同。

    两个分支都经过 _BACKENDS 里注册的包装函数，因此**输出形状与输入形状一致**。
    """
    return get_propagation(backend)(u_in, z=-z, wavelength=wavelength, pitch=pitch)


def backend_description(backend):
    if backend == "asm":
        return ("ASM 带限（ASM_Band_limit，与本文 v11 同一函数同一符号；"
                "bandlimit='limit', cut='cut', z 取负）。"
                "这也是 HoloNet 官方仓库实际使用的（且是唯一可用的）传播算子")
    if backend == "fresnel":
        return ("Fresnel 近似（H = exp(-j*pi*lam*z*(fx^2+fy^2))，"
                "= Ryu 2022 论文式(2) 原文口径）。"
                "注意：**不是** HoloNet 官方的（官方无 Fresnel 实现）；"
                "补边/FFT/裁剪流程与 ASM 分支完全一致，故差异可纯归因于 H 的表达式")
    return f"未知 PROP_BACKEND: {backend!r}"


if __name__ == "__main__":
    # 自检：形状一致性、有限性、z=0 退化、两个分支的差异量级
    torch.manual_seed(0)
    pitch, lam = 3.6e-6, 532e-9

    print("--- 形状一致性（10 个 z 值 x 两个分支 x 三种输入维度）---")
    for shape in [(64, 128), (1, 64, 128), (2, 1, 64, 128)]:
        field = torch.randn(*shape, dtype=torch.complex64)
        for name in ("asm", "fresnel"):
            shapes = set()
            for z in (0.0, 1e-3, 50e-3, 180e-3, 205e-3, 230e-3, 250e-3,
                      -205e-3, 1.0, 5.0):
                out = propagate_reconstruct(field, z=z, wavelength=lam,
                                            pitch=pitch, backend=name)
                shapes.add(tuple(out.shape))
                assert torch.isfinite(out).all(), f"{name} z={z} 出现非有限值"
            assert shapes == {tuple(shape)}, \
                f"{name} 输出形状与输入不一致: {shapes} vs {shape}"
            print(f"  in {str(shape):<20} {name:<8} -> 形状恒为 {shape} ✓")

    print("\n--- z=0 应退化为恒等传播 ---")
    field = torch.randn(64, 128, dtype=torch.complex64)
    for name in ("asm", "fresnel"):
        z0 = propagate_reconstruct(field, z=0.0, wavelength=lam,
                                   pitch=pitch, backend=name).squeeze()
        residual = (z0 - field).abs().max().item()
        print(f"  {name:<8} max|out - in| = {residual:.3e}  "
              f"（~1e-6 是 float32 FFT 的舍入，不是错误）")
        assert residual < 1e-4, f"{name} 在 z=0 没有退化为恒等"

    print("\n--- ASM vs Fresnel 的差异量级（同条件）---")
    for z_mm in (10, 50, 205, 400):
        a = propagate_reconstruct(field, z=z_mm * 1e-3, wavelength=lam,
                                  pitch=pitch, backend="asm")
        f = propagate_reconstruct(field, z=z_mm * 1e-3, wavelength=lam,
                                  pitch=pitch, backend="fresnel")
        # 用"振幅图"的差异衡量，这是 PSNR 真正关心的量
        amp_diff = (a.abs() - f.abs()).abs().max().item()
        print(f"  z={z_mm:>4} mm : max|H_asm - H_fresnel| = "
              f"{(a - f).abs().max().item():.4e}   "
              f"max||a_asm| - |a_fresnel|| = {amp_diff:.4e}")
    print("  （差异随 z 增大而增大属预期：Fresnel 是 ASM 的近轴近似，")
    print("    相位误差 ~ (lam*f)^4 的高阶项，短距离小、长距离大）")
    print("\nOK")
