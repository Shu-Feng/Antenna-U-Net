import torch
import torch.fft as fft
import numpy as np


def ASM_Band_limit(uin, z, lamda, pitch, bandlimit='limit', cut='cut'):
    """
    Angular Spectrum Method with optional band-limiting and cropping.

    Parameters:
        uin (torch.Tensor): Input field (complex amplitude) to be propagated.
        z (float): Propagation distance.
        lamda (float): Wavelength of the light.
        pitch (float): Pixel pitch of the input field.
        bandlimit (str): If 'limit', applies band-limiting to the transfer function.
        cut (str): If 'cut', crops the result back to the original size.

    Returns:
        torch.Tensor: The propagated field (complex amplitude).
    """

    # cast z / lamda to tensors
    if not isinstance(z, torch.Tensor):
        z = torch.tensor(z, dtype=torch.float32)
    if not isinstance(lamda, torch.Tensor):
        lamda = torch.tensor(lamda, dtype=torch.float32)
    # Original field dimensions (renamed to height and width)
    height, width = uin.shape[-2:]

    # Padding dimensions
    height_padded = height * 2
    width_padded = width * 2

    # Frequency domain sampling
    u0 = 1 / (width_padded * pitch)  # Sampling interval in x
    v0 = 1 / (height_padded * pitch)  # Sampling interval in y

    # Meshgrid in the frequency domain
    yy = torch.arange(-height_padded / 2, height_padded / 2, device=uin.device)
    xx = torch.arange(-width_padded / 2, width_padded / 2, device=uin.device)
    v, u = torch.meshgrid(yy * v0, xx * u0)

    # Transfer function
    trans = torch.exp(1j * 2 * np.pi / lamda * z * torch.sqrt(1 - (lamda * u) ** 2 - (lamda * v) ** 2))
    # trans[(lamda * u) ** 2 + (lamda * v) ** 2 > 1] = 0  # Handle evanescent waves (optional)

    # Apply band-limiting if specified
    if bandlimit == 'limit':
        # axis pairing fixed 2026-09-24: the band limit derived from an axis sampling
        # interval is applied to that same axis, matching prop_v2.ASM_split.
        xlimit = 1 / torch.sqrt((2 * u0 * z) ** 2 + 1) / lamda
        ylimit = 1 / torch.sqrt((2 * v0 * z) ** 2 + 1) / lamda
        # original pairing - kept verbatim to reproduce results produced before 2026-09-24
        # xlimit = 1 / torch.sqrt((2 * v0 * z) ** 2 + 1) / lamda
        # ylimit = 1 / torch.sqrt((2 * u0 * z) ** 2 + 1) / lamda
        trans[torch.abs(u) > xlimit] = 0
        trans[torch.abs(v) > ylimit] = 0

    # Padding the input field
    padded_field = torch.zeros_like(trans, dtype=uin.dtype, device=uin.device)
    padded_field[
    height_padded // 2 - height // 2: height_padded // 2 + height // 2,
    width_padded // 2 - width // 2: width_padded // 2 + width // 2,
    ] = uin

    # Angular spectrum propagation
    fft_uin = fft.fftshift(fft.fft2(fft.fftshift(padded_field)))
    propagated = fft.fftshift(fft.ifft2(fft.fftshift(fft_uin * trans)))

    # Cropping back to the original size if specified
    if cut == 'cut':
        propagated = propagated[
                     height_padded // 2 - height // 2: height_padded // 2 + height // 2,
                     width_padded // 2 - width // 2: width_padded // 2 + width // 2,
                     ]
    propagated = propagated.unsqueeze(0).unsqueeze(0)  # to (1,1,H,W)
    return propagated


def ASM_Band_limit2(uin, z, lamda, pitch, bandlimit='limit', cut='cut'):
    """Angular-spectrum propagation with batch support.

    ``uin`` must have shape (B, C, H, W) or (H, W).
    """

    # expand a 2D input to 4D
    if uin.dim() == 2:
        uin = uin.unsqueeze(0).unsqueeze(0)

    B, C, height, width = uin.shape


    # cast z / lamda to tensors
    if not isinstance(z, torch.Tensor):
        z = torch.tensor([z] * B, dtype=torch.float32, device=uin.device)
    if not isinstance(lamda, torch.Tensor):
        lamda = torch.tensor([lamda] * B, dtype=torch.float32, device=uin.device)


    # reshape for broadcasting
    z = z.view(B, 1, 1, 1)
    lamda = lamda.view(B, 1, 1, 1)

    height_padded, width_padded = height * 2, width * 2
    u0 = 1 / (width_padded * pitch)
    v0 = 1 / (height_padded * pitch)

    # frequency grid
    yy = torch.arange(-height_padded / 2, height_padded / 2, device=uin.device)
    xx = torch.arange(-width_padded / 2, width_padded / 2, device=uin.device)
    v, u = torch.meshgrid(yy * v0, xx * u0, indexing='ij')


    # add a batch dim for broadcasting
    u = u.unsqueeze(0).unsqueeze(0)
    v = v.unsqueeze(0).unsqueeze(0)

    # transfer function
    trans = torch.exp(1j * 2 * np.pi / lamda * z * torch.sqrt(1 - (lamda * u) ** 2 - (lamda * v) ** 2))

    if bandlimit == 'limit':
        # axis pairing fixed 2026-09-24: the band limit derived from an axis sampling
        # interval is applied to that same axis, matching prop_v2.ASM_split.
        xlimit = 1 / torch.sqrt((2 * u0 * z) ** 2 + 1) / lamda
        ylimit = 1 / torch.sqrt((2 * v0 * z) ** 2 + 1) / lamda
        # original pairing - kept verbatim to reproduce results produced before 2026-09-24
        # xlimit = 1 / torch.sqrt((2 * v0 * z) ** 2 + 1) / lamda
        # ylimit = 1 / torch.sqrt((2 * u0 * z) ** 2 + 1) / lamda
        trans[torch.abs(u) > xlimit] = 0
        trans[torch.abs(v) > ylimit] = 0

    # Padding
    padded_field = torch.zeros((B, C, height_padded, width_padded), dtype=uin.dtype, device=uin.device)
    padded_field[
        :, :,
        height_padded // 2 - height // 2: height_padded // 2 + height // 2,
        width_padded // 2 - width // 2: width_padded // 2 + width // 2,
    ] = uin

    # propagate
    fft_uin = fft.fftshift(fft.fft2(fft.fftshift(padded_field, dim=(-2, -1)), dim=(-2, -1)), dim=(-2, -1))
    propagated = fft.fftshift(fft.ifft2(fft.fftshift(fft_uin * trans, dim=(-2, -1)), dim=(-2, -1)), dim=(-2, -1))

    # crop
    if cut == 'cut':
        propagated = propagated[
            :, :,
            height_padded // 2 - height // 2: height_padded // 2 + height // 2,
            width_padded // 2 - width // 2: width_padded // 2 + width // 2,
        ]

    return propagated  # returns (B,C,H,W)