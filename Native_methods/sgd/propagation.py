"""Matrix angular-spectrum propagation on independent source and target grids."""

import math
from dataclasses import dataclass

import numpy as np
import torch

EPS_DOUBLE = float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class Plane:
    width: int
    height: int
    dx: float
    dy: float

    @property
    def shape(self):
        return self.height, self.width


@dataclass(frozen=True)
class FrequencyGrid:
    width: int
    height: int
    dfx: float
    dfy: float
    fx_use: float
    fy_use: float
    quality: str
    capped: bool


def estimate_mtp_bytes(source, destination, n1, m1):
    m0, n0 = source.shape
    m2, n2 = destination.shape
    kernels = 8 * (m1 * (m0 + m2 + n1) + n1 * (n0 + n2))
    work = 8 * (m1 * n1 + m1 * n0 + m2 * n1) + 12 * m0 * n0 + 8 * m2 * n2
    return kernels + 2.5 * work


def estimate_memory_budget(device):
    if device.type == "cuda":
        budget = 0.42 * torch.cuda.mem_get_info(device)[0]
    else:
        try:
            import psutil

            budget = min(0.22 * psutil.virtual_memory().available, 3 * 1024**3)
        except ImportError:
            budget = 2 * 1024**3
    return max(budget, 256 * 1024**2)


def ceil8(value):
    return max(8, 8 * math.ceil(value / 8))


def choose_frequency_grid(source, destination, wavelength, z, shift, device,
                          quality="auto", s1_max=3, manual=(1, 1)):
    n0, m0 = source.width, source.height
    lx0, ly0 = n0 * source.dx, m0 * source.dy
    x_dst = destination.width * destination.dx / 2 + abs(shift[0])
    y_dst = destination.height * destination.dy / 2 + abs(shift[1])
    native_x, native_y = 1 / lx0, 1 / ly0
    k0 = 1 / wavelength
    fx = min(1 / (2 * source.dx), 1 / (2 * destination.dx), k0)
    fy = min(1 / (2 * source.dy), 1 / (2 * destination.dy), k0)

    if quality == "auto" and device.type != "cuda":
        quality = "economy"
    if quality == "manual":
        n1 = ceil8(max(n0, math.floor(manual[0] * n0 + 0.5)))
        m1 = ceil8(max(m0, math.floor(manual[1] * m0 + 0.5)))
        dfx, dfy = 1 / (source.dx * n1), 1 / (source.dy * m1)
    else:
        dfx, dfy = native_x, native_y
        if quality == "bandlimited" and abs(z) >= 10 * np.spacing(wavelength):
            wx, wy = max(lx0 / 2, x_dst), max(ly0 / 2, y_dst)
            fx = min(fx, wx / (wavelength * math.hypot(wx, z)))
            fy = min(fy, wy / (wavelength * math.hypot(wy, z)))
        elif quality in {"auto", "accurate"}:
            # Sample the transfer function at the fastest phase variation.
            corner_x, corner_y = fx, fy
            alpha = k0**2 - fx**2 - fy**2
            if alpha <= 0:
                factor = 0.999 * k0 / math.hypot(fx, fy)
                corner_x, corner_y = fx * factor, fy * factor
                alpha = k0**2 - corner_x**2 - corner_y**2
            chirp_factor = 2 * math.pi * abs(z) / math.sqrt(alpha)
            cap = max(s1_max, 4) if quality == "accurate" else s1_max
            dfx = max(native_x / cap, min(native_x, 1 / max(2 * x_dst, EPS_DOUBLE),
                                          math.pi / max(chirp_factor * corner_x, EPS_DOUBLE)))
            dfy = max(native_y / cap, min(native_y, 1 / max(2 * y_dst, EPS_DOUBLE),
                                          math.pi / max(chirp_factor * corner_y, EPS_DOUBLE)))
        n1, m1 = ceil8(math.ceil(2 * fx / dfx)), ceil8(math.ceil(2 * fy / dfy))
        dfx, dfy = 2 * fx / n1, 2 * fy / m1

    n_native = ceil8(math.ceil(2 * fx / native_x))
    m_native = ceil8(math.ceil(2 * fy / native_y))
    budget = estimate_memory_budget(device)
    estimate = estimate_mtp_bytes(source, destination, n1, m1)
    capped = estimate > budget
    if capped:
        # Reduce frequency oversampling before cutting the image bandwidth.
        factor = math.sqrt(budget / estimate)
        n1 = max(n_native, ceil8(n_native + math.floor((n1 - n_native) * factor)))
        m1 = max(m_native, ceil8(m_native + math.floor((m1 - m_native) * factor)))
        for _ in range(40):
            if estimate_mtp_bytes(source, destination, n1, m1) <= budget or (
                n1 == n_native and m1 == m_native
            ):
                break
            n1 = max(n_native, ceil8(math.floor(0.9 * n1)))
            m1 = max(m_native, ceil8(math.floor(0.9 * m1)))
        dfx, dfy = 2 * fx / n1, 2 * fy / m1
        if estimate_mtp_bytes(source, destination, n1, m1) > budget:
            n1, m1 = max(8, ceil8(math.floor(n1 * factor))), max(8, ceil8(math.floor(m1 * factor)))
            for _ in range(40):
                if estimate_mtp_bytes(source, destination, n1, m1) <= budget:
                    break
                n1, m1 = max(8, ceil8(math.floor(0.9 * n1))), max(8, ceil8(math.floor(0.9 * m1)))
            fx, fy = n1 * dfx / 2, m1 * dfy / 2

    return FrequencyGrid(n1, m1, dfx, dfy, fx, fy, quality, capped)


def centered_axis(count, pitch, device, shift=0):
    return (torch.arange(count, device=device, dtype=torch.float64) - count / 2) * pitch + shift


def complex_matmul(a, b):
    ar, ai = a
    br, bi = b
    return ar @ br - ai @ bi, ar @ bi + ai @ br


class ASMMatrixPropagator:
    """Matrix Fourier transforms with independent input/output x and y grids."""

    def __init__(self, source, destination, freq, wavelength, z, shift, device,
                 physical_scale=False):
        x0 = centered_axis(source.width, source.dx, device)
        y0 = centered_axis(source.height, source.dy, device)
        x2 = centered_axis(destination.width, destination.dx, device, shift[0])
        y2 = centered_axis(destination.height, destination.dy, device, shift[1])
        fx = centered_axis(freq.width, freq.dfx, device)
        fy = centered_axis(freq.height, freq.dfy, device)

        def kernel(a, b, sign):
            phase = (sign * 2 * math.pi) * torch.outer(a, b)
            return phase.cos().float(), phase.sin().float()

        self.ky = kernel(fy, y0, -1)
        self.kx = kernel(x0, fx, -1)
        self.ky_inv = kernel(y2, fy, 1)
        self.kx_inv = kernel(fx, x2, 1)

        k0 = 1 / wavelength
        radial_sq = fy[:, None].square() + fx.square()
        alpha_sq = k0**2 - radial_sq
        mask = (alpha_sq >= 0) & (fx.abs() <= freq.fx_use) & (fy[:, None].abs() <= freq.fy_use)
        alpha_sq.masked_fill_(~mask, 0)
        # Remove the spatially constant carrier without subtracting close wavenumbers.
        phase = (-2 * math.pi * z) * radial_sq / (alpha_sq.sqrt() + k0)
        self.transfer = (phase.cos() * mask).float(), (phase.sin() * mask).float()
        self.scale_fwd = source.dx * source.dy if physical_scale else 1.0
        self.scale_inv = freq.dfx * freq.dfy if physical_scale else 1 / (freq.width * freq.height)

    def __call__(self, phase):
        field = complex_matmul(self.ky, (phase.cos(), phase.sin()))
        real, imag = complex_matmul(field, self.kx)
        hr, hi = self.transfer
        real, imag = real * self.scale_fwd, imag * self.scale_fwd
        field = real * hr - imag * hi, real * hi + imag * hr
        real, imag = complex_matmul(complex_matmul(self.ky_inv, field), self.kx_inv)
        return (real * self.scale_inv).square() + (imag * self.scale_inv).square()


