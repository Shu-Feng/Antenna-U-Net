"""

holonet.py:50               'fresnel': propagation_fresnel). Default ASM.
utils/utils.py:347          prop_model: 'ASM', 'MODEL', 'fresnel', ...
algorithms.py:37            ex) 'ASM', 'fresnel', 'model'
--------------------------------------------------------------------------------
--------------------------------------------------------------------------------
"""

import math

import torch

from ASM import ASM_Band_limit


# =====================================================================
# =====================================================================

def propagate_asm(u_in, z, wavelength, pitch, bandlimit="limit", cut="cut"):
    return ASM_Band_limit(
        uin=u_in,
        z=z,
        lamda=wavelength,
        pitch=pitch,
        bandlimit=bandlimit,
        cut=cut,
    )


# =====================================================================
# =====================================================================

def propagate_fresnel(u_in, z, wavelength, pitch, cut="cut"):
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
        raise ValueError(f"u_in dim must be 2/3/4, got {original_dim}")

    batch, channels, height, width = u_in.shape
    height_padded, width_padded = height * 2, width * 2

# (N_padded * pitch)）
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

    #
    #        (B, 1, 1) * (B, 1, 1)  ->  (B, B, 1)
    coef = (lam_b * z_b).reshape(batch, 1, 1, 1)     # (B, 1, 1, 1)
    trans = torch.exp(-1j * math.pi * coef * (u ** 2 + v ** 2))
    assert trans.shape == (batch, 1, height_padded, width_padded), trans.shape

# crop flow matches propagate_asm ----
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
# =====================================================================

# =====================================================================
# =====================================================================
#       propagated = propagated.unsqueeze(0).unsqueeze(0)


def _call_asm_with_shape_guard(u_in, z, wavelength, pitch):
    """
    "the number of sizes provided (2) must be greater or equal to ..."。
    """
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
            f"unknown PROP_BACKEND: {backend!r}; choose {sorted(_BACKENDS)}") from None


def propagate_reconstruct(u_in, z, wavelength, pitch, backend="asm"):
    return get_propagation(backend)(u_in, z=-z, wavelength=wavelength, pitch=pitch)


def backend_description(backend):
    if backend == "asm":
        return ("ASM band-limited (ASM_Band_limit, same function/sign as v11;"
                "bandlimit='limit', cut='cut', z negated)."
                "This is the only propagation operator used by the official HoloNet repo")
    if backend == "fresnel":
        return ("Fresnel approximation (H = exp(-j*pi*lam*z*(fx^2+fy^2)),"
                "= Fresnel transfer function of the reference paper, Eq. (2))."
                "Note: NOT the official HoloNet one (no Fresnel implementation there);"
                "padding/FFT/crop match the ASM branch, so differences come only from H")
    return f"unknown PROP_BACKEND: {backend!r}"


if __name__ == "__main__":
    torch.manual_seed(0)
    pitch, lam = 3.6e-6, 532e-9

    print("--- shape consistency (10 z x 2 backends x 3 input dims) ---")
    for shape in [(64, 128), (1, 64, 128), (2, 1, 64, 128)]:
        field = torch.randn(*shape, dtype=torch.complex64)
        for name in ("asm", "fresnel"):
            shapes = set()
            for z in (0.0, 1e-3, 50e-3, 180e-3, 205e-3, 230e-3, 250e-3,
                      -205e-3, 1.0, 5.0):
                out = propagate_reconstruct(field, z=z, wavelength=lam,
                                            pitch=pitch, backend=name)
                shapes.add(tuple(out.shape))
                assert torch.isfinite(out).all(), f"{name} z={z} produced non-finite values"
            assert shapes == {tuple(shape)}, \
                f"{name} output shape mismatch: {shapes} vs {shape}"
            print(f"  in {str(shape):<20} {name:<8} -> shape stays {shape} OK")

    print("\n--- z=0 should reduce to identity ---")
    field = torch.randn(64, 128, dtype=torch.complex64)
    for name in ("asm", "fresnel"):
        z0 = propagate_reconstruct(field, z=0.0, wavelength=lam,
                                   pitch=pitch, backend=name).squeeze()
        residual = (z0 - field).abs().max().item()
        print(f"  {name:<8} max|out - in| = {residual:.3e}  "
              f"(~1e-6 is float32 FFT rounding, not an error)")
        assert residual < 1e-4, f"{name} is not identity at z=0"

    print("\n--- ASM vs Fresnel difference (same condition) ---")
    for z_mm in (10, 50, 205, 400):
        a = propagate_reconstruct(field, z=z_mm * 1e-3, wavelength=lam,
                                  pitch=pitch, backend="asm")
        f = propagate_reconstruct(field, z=z_mm * 1e-3, wavelength=lam,
                                  pitch=pitch, backend="fresnel")
        amp_diff = (a.abs() - f.abs()).abs().max().item()
        print(f"  z={z_mm:>4} mm : max|H_asm - H_fresnel| = "
              f"{(a - f).abs().max().item():.4e}   "
              f"max||a_asm| - |a_fresnel|| = {amp_diff:.4e}")
    print("  (difference grows with z as expected: Fresnel is the paraxial ASM approximation,")
    print("    phase error ~ (lam*f)^4, small at short z and larger at long z)")
    print("\nOK")
