"""Band-limited angular spectrum propagation."""

import numpy as np
import torch
import torch.fft as fft


def ASM_Band_limit(uin, z, lamda, pitch, bandlimit="limit", cut="cut"):
    """Propagate a complex field (H, W) and return it as (1, 1, H, W)."""
    if not isinstance(z, torch.Tensor):
        z = torch.tensor(z, dtype=torch.float32)
    if not isinstance(lamda, torch.Tensor):
        lamda = torch.tensor(lamda, dtype=torch.float32)

    height, width = uin.shape[-2:]
    height_padded, width_padded = height * 2, width * 2

    u0 = 1 / (width_padded * pitch)
    v0 = 1 / (height_padded * pitch)

    yy = torch.arange(-height_padded / 2, height_padded / 2, device=uin.device)
    xx = torch.arange(-width_padded / 2, width_padded / 2, device=uin.device)
    v, u = torch.meshgrid(yy * v0, xx * u0, indexing="ij")

    trans = torch.exp(
        1j * 2 * np.pi / lamda * z
        * torch.sqrt(1 - (lamda * u) ** 2 - (lamda * v) ** 2)
    )

    if bandlimit == "limit":
        # Each axis is limited by its own sampling interval.
        xlimit = 1 / torch.sqrt((2 * u0 * z) ** 2 + 1) / lamda
        ylimit = 1 / torch.sqrt((2 * v0 * z) ** 2 + 1) / lamda
        trans[torch.abs(u) > xlimit] = 0
        trans[torch.abs(v) > ylimit] = 0

    padded_field = torch.zeros_like(trans, dtype=uin.dtype, device=uin.device)
    padded_field[
        height_padded // 2 - height // 2: height_padded // 2 + height // 2,
        width_padded // 2 - width // 2: width_padded // 2 + width // 2,
    ] = uin

    fft_uin = fft.fftshift(fft.fft2(fft.fftshift(padded_field)))
    propagated = fft.fftshift(fft.ifft2(fft.fftshift(fft_uin * trans)))

    if cut == "cut":
        propagated = propagated[
            height_padded // 2 - height // 2: height_padded // 2 + height // 2,
            width_padded // 2 - width // 2: width_padded // 2 + width // 2,
        ]
    return propagated.unsqueeze(0).unsqueeze(0)
