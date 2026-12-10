"""Reconstruction propagation: band-limited ASM or a Fresnel transfer function."""

import math

import torch

from ASM import ASM_Band_limit


def propagate_asm(u_in, z, wavelength, pitch, bandlimit="limit", cut="cut"):
    return ASM_Band_limit(
        uin=u_in, z=z, lamda=wavelength, pitch=pitch,
        bandlimit=bandlimit, cut=cut,
    )


def propagate_fresnel(u_in, z, wavelength, pitch, cut="cut"):
    """Single-FFT Fresnel propagation, H = exp(-j*pi*lam*z*(fx^2 + fy^2))."""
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
        u_in = u_in.unsqueeze(0)
    elif original_dim != 4:
        raise ValueError(f"expected a 2/3/4-dim input, got {original_dim}")

    batch, channels, height, width = u_in.shape
    height_padded, width_padded = height * 2, width * 2

    u0 = 1.0 / (width_padded * pitch)
    v0 = 1.0 / (height_padded * pitch)

    yy = torch.arange(-height_padded / 2, height_padded / 2, device=u_in.device)
    xx = torch.arange(-width_padded / 2, width_padded / 2, device=u_in.device)
    v, u = torch.meshgrid(yy * v0, xx * u0, indexing="ij")

    z_b = z.to(u_in.device).reshape(-1, 1, 1)
    lam_b = wavelength.to(u_in.device).reshape(-1, 1, 1)
    if z_b.size(0) == 1:
        z_b = z_b.expand(batch, -1, -1)
    if lam_b.size(0) == 1:
        lam_b = lam_b.expand(batch, -1, -1)
    assert z_b.size(0) == batch and lam_b.size(0) == batch

    u = u.unsqueeze(0).unsqueeze(0)
    v = v.unsqueeze(0).unsqueeze(0)

    # Keep the scalar coefficient at (B, 1, 1, 1); multiplying two (B, 1, 1)
    # tensors would broadcast to (B, B, 1).
    coef = (lam_b * z_b).reshape(batch, 1, 1, 1)
    trans = torch.exp(-1j * math.pi * coef * (u ** 2 + v ** 2))
    assert trans.shape == (batch, 1, height_padded, width_padded), trans.shape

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


def _call_asm_with_shape_guard(u_in, z, wavelength, pitch):
    """ASM_Band_limit only accepts a 2D field and always returns (1, 1, H, W)."""
    original_shape = tuple(u_in.shape)
    height, width = original_shape[-2:]

    if len(original_shape) == 2:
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
            f"unknown PROP_BACKEND: {backend!r}; choose {sorted(_BACKENDS)}"
        ) from None


def propagate_reconstruct(u_in, z, wavelength, pitch, backend="asm"):
    """ASM is called with a negated distance; Fresnel keeps the caller's sign."""
    effective_z = -z if backend == "asm" else z
    return get_propagation(backend)(u_in, z=effective_z,
                                    wavelength=wavelength, pitch=pitch)


def backend_description(backend):
    if backend == "asm":
        return ("ASM band-limited (z negated, bandlimit='limit', cut='cut'); "
                "the operator used by the HoloNet reference implementation")
    if backend == "fresnel":
        return ("Fresnel transfer function H = exp(-j*pi*lam*z*(fx^2+fy^2)); "
                "same padding/FFT/crop as the ASM branch")
    return f"unknown PROP_BACKEND: {backend!r}"
