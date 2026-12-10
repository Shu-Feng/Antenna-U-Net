"""Padded angular-spectrum propagation for DPM.

Positive z maps the target to the SLM; negative z reconstructs at the target.
"""

import numpy as np
import torch
import torch.fft as fft


def _frequency_grid(height, width, pitch, device):
    """Return the frequency grid of the doubled propagation canvas."""
    height_padded = height * 2
    width_padded = width * 2
    u0 = 1.0 / (width_padded * pitch)
    v0 = 1.0 / (height_padded * pitch)

    yy = torch.arange(-height_padded / 2, height_padded / 2, device=device)
    xx = torch.arange(-width_padded / 2, width_padded / 2, device=device)
    v, u = torch.meshgrid(yy * v0, xx * u0, indexing="ij")
    return u, v


def precompute_H(z, wavelength, pitch, height, width, device="cuda", bandlimit=True):
    """
    Pre-compute the band-limited ASM transfer function H(fx, fy; z).

    Parameters
    ----------
    z : float
        Propagation distance in metres.  Negative = SLM -> target.
    wavelength : float
        Wavelength in metres.
    pitch : float
        SLM pixel pitch in metres.
    height, width : int
        Spatial resolution of the (unpadded) field, i.e. 2160 x 3840.
    device : torch.device
        Device on which to place the kernel.
    bandlimit : bool
        Whether to apply the Matsushima band-limit mask (default True).

    Returns
    -------
    H : torch.Tensor
        Complex transfer function of shape (2*height, 2*width).
    """
    if not isinstance(z, torch.Tensor):
        z = torch.tensor(z, dtype=torch.float32, device=device)

    u, v = _frequency_grid(height, width, pitch, device)

    # Clamp evanescent components before sqrt.  The band-limit mask removes
    # them afterwards, but clamping keeps the intermediate kernel finite and
    # avoids NaNs when a different pitch/resolution is configured.
    radicand = 1.0 - (wavelength * u) ** 2 - (wavelength * v) ** 2
    trans = torch.exp(
        1j
        * 2.0
        * np.pi
        / wavelength
        * z
        * torch.sqrt(torch.clamp(radicand, min=0.0))
    )

    if bandlimit:
        height_padded = height * 2
        width_padded = width * 2
        u0 = 1.0 / (width_padded * pitch)
        v0 = 1.0 / (height_padded * pitch)
        xlimit = 1.0 / torch.sqrt((2.0 * u0 * z) ** 2 + 1.0) / wavelength
        ylimit = 1.0 / torch.sqrt((2.0 * v0 * z) ** 2 + 1.0) / wavelength
        mask = (torch.abs(u) <= xlimit) & (torch.abs(v) <= ylimit)
        trans = trans * mask

    return trans


def propagate(u_in, H, height, width):
    """
    Propagate a complex field with a pre-computed transfer function H.

    Parameters
    ----------
    u_in : torch.Tensor
        Complex field of shape (1, 1, height, width) or (height, width).
    H : torch.Tensor
        Pre-computed transfer function from precompute_H().
    height, width : int
        Original (unpadded) spatial resolution.

    Returns
    -------
    u_out : torch.Tensor
        Propagated complex field of shape (1, 1, height, width).
    """
    if u_in.dim() == 2:
        u_in = u_in.unsqueeze(0).unsqueeze(0)

    h_padded, w_padded = H.shape[-2:]
    padded_field = torch.zeros_like(H)
    top, left = h_padded // 2 - height // 2, w_padded // 2 - width // 2
    roi = (slice(top, top + height), slice(left, left + width))
    padded_field[roi] = u_in

    U1 = fft.fftshift(fft.fft2(fft.fftshift(padded_field)))
    U2 = U1 * H
    u_out = fft.fftshift(fft.ifft2(fft.fftshift(U2)))

    u_out = u_out[roi]
    return u_out.unsqueeze(0).unsqueeze(0)


class ASMPropagator:
    """Convenience wrapper: precompute H once, call propagate() many times."""

    def __init__(self, z, wavelength, pitch, height, width, device="cuda", bandlimit=True):
        self.z = z
        self.wavelength = wavelength
        self.pitch = pitch
        self.height = height
        self.width = width
        self.H = precompute_H(z, wavelength, pitch, height, width, device, bandlimit)

    def __call__(self, u_in):
        return propagate(u_in, self.H, self.height, self.width)
