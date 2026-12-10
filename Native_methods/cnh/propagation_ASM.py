"""
This is the script that is used for the wave propagation using the angular spectrum method (ASM). Refer to 
Goodman, Joseph W. Introduction to Fourier optics. Roberts and Company Publishers, 2005, for principle details.

This code and data is released under the Creative Commons Attribution-NonCommercial 4.0 International license (CC BY-NC.) In a nutshell:
    # The license is only for non-commercial use (commercial licenses can be obtained from Stanford).
    # The material is provided as-is, with no warranties whatsoever.
    # If you publish any code, data, or scientific work based on this, please cite our work.

Technical Paper:
Y. Peng, S. Choi, N. Padmanaban, G. Wetzstein. Neural Holography with Camera-in-the-loop Training. ACM TOG (SIGGRAPH Asia), 2020.
"""

import math
import os
import torch
import numpy as np
import utils.utils as utils
import torch.fft

# ---- 本地改动（相对官方原文）----
# 官方原文为顶层 `from aotools.functions import zernikeArray`。
# zernikeArray 只在 propagation_ASM_zernike 里用到，普通的 propagation_ASM 完全不需要。
# 这里改为惰性/容错导入：没装 aotools 也能正常使用 propagation_ASM，
# 只有真正调用 zernike 相关函数时才会报错提示安装。
try:
    from aotools.functions import zernikeArray
except ImportError:  # pragma: no cover
    zernikeArray = None  # 仅在调用 zernike 函数时需要，届时会抛明确错误
# ---- 本地改动结束 ----


def propagation_ASM(u_in, feature_size, wavelength, z, linear_conv=True,
                    padtype='zero', return_H=False, precomped_H=None,
                    return_H_exp=False, precomped_H_exp=None,
                    dtype=torch.float32):
    """Propagates the input field using the angular spectrum method

    Inputs
    ------
    u_in: PyTorch Complex tensor (torch.cfloat) of size (num_images, 1, height, width) -- updated with PyTorch 1.7.0
    feature_size: (height, width) of individual holographic features in m
    wavelength: wavelength in m
    z: propagation distance
    linear_conv: if True, pad the input to obtain a linear convolution
    padtype: 'zero' to pad with zeros, 'median' to pad with median of u_in's
        amplitude
    return_H[_exp]: used for precomputing H or H_exp, ends the computation early
        and returns the desired variable
    precomped_H[_exp]: the precomputed value for H or H_exp
    dtype: torch dtype for computation at different precision

    Output
    ------
    tensor of size (num_images, 1, height, width, 2)
    """
    
    
    if linear_conv:
        # preprocess with padding for linear conv.
        input_resolution = u_in.size()[-2:]
        conv_size = [i * 2 for i in input_resolution]
        if padtype == 'zero':
            padval = 0
        elif padtype == 'median':
            padval = torch.median(torch.pow((u_in**2).sum(-1), 0.5))
        u_in = utils.pad_image(u_in, conv_size, padval=padval, stacked_complex=False)

    if precomped_H is None and precomped_H_exp is None:
        # resolution of input field, should be: (num_images, num_channels, height, width, 2)
        field_resolution = u_in.size()

        # number of pixels
        num_y, num_x = field_resolution[2], field_resolution[3]

        # sampling inteval size
        dy, dx = feature_size
        # ---- 本地改动（相对官方原文）----
        # 官方原文此处有一行 print("dy,dx,lambda", dy, dx, wavelength)，
        # 在 4K 训练循环里每个 batch 都会刷屏，这里改为默认静默；
        # 需要调试时把环境变量 OFFICIAL_ASM_DEBUG 设为 1 即可恢复打印。
        if os.environ.get("OFFICIAL_ASM_DEBUG", "0") == "1":
            print("dy,dx,lambda", dy, dx, wavelength)
        # ---- 本地改动结束 ----

        # size of the field
        y, x = (dy * float(num_y), dx * float(num_x))

        # frequency coordinates sampling
        fy = np.linspace(-1 / (2 * dy) + 0.5 / (2 * y), 1 / (2 * dy) - 0.5 / (2 * y), num_y)
        fx = np.linspace(-1 / (2 * dx) + 0.5 / (2 * x), 1 / (2 * dx) - 0.5 / (2 * x), num_x)

        # momentum/reciprocal space
        FX, FY = np.meshgrid(fx, fy)

        # transfer function in numpy (omit distance)
        HH = 2 * math.pi * np.sqrt(1 / wavelength**2 - (FX**2 + FY**2))

        # create tensor & upload to device (GPU)
        H_exp = torch.tensor(HH, dtype=dtype).to(u_in.device)

        ###
        # here one may iterate over multiple distances, once H_exp is uploaded on GPU

        # reshape tensor and multiply
        H_exp = torch.reshape(H_exp, (1, 1, *H_exp.size()))

    # handle loading the precomputed H_exp value, or saving it for later runs
    elif precomped_H_exp is not None:
        H_exp = precomped_H_exp

    if precomped_H is None:
        # multiply by distance
        H_exp = torch.mul(H_exp, z)

        # band-limited ASM - Matsushima et al. (2009)
        fy_max = 1 / np.sqrt((2 * z * (1 / y))**2 + 1) / wavelength
        fx_max = 1 / np.sqrt((2 * z * (1 / x))**2 + 1) / wavelength
        H_filter = torch.tensor(((np.abs(FX) < fx_max) & (np.abs(FY) < fy_max)).astype(np.uint8), dtype=dtype)

        # get real/img components
        H_real, H_imag = utils.polar_to_rect(H_filter.to(u_in.device), H_exp)

        H = torch.stack((H_real, H_imag), 4)
        H = utils.ifftshift(H)
        H = torch.view_as_complex(H)
    else:
        H = precomped_H

    # return for use later as precomputed inputs
    if return_H_exp:
        return H_exp
    if return_H:
        return H

    # For who cannot use Pytorch 1.7.0 and its Complex tensors support:
    # # angular spectrum
    # U1 = torch.fft(utils.ifftshift(u_in), 2, True)
    #
    # # convolution of the system
    # U2 = utils.mul_complex(H, U1)
    #
    # # Fourier transform of the convolution to the observation plane
    # u_out = utils.fftshift(torch.ifft(U2, 2, True))

    U1 = torch.fft.fftn(utils.ifftshift(u_in), dim=(-2, -1), norm='ortho')

    U2 = H * U1

    u_out = utils.fftshift(torch.fft.ifftn(U2, dim=(-2, -1), norm='ortho'))

    if linear_conv:
        # return utils.crop_image(u_out, input_resolution) # using stacked version
        return utils.crop_image(u_out, input_resolution, pytorch=True, stacked_complex=False)  # using complex tensor
    else:
        return u_out


def propagation_ASM_zernike(u_in, feature_size, wavelength, z, linear_conv=True,
                            padtype='zero', coeffs=None, zernike=None, adjoint=False,
                            return_H=False, precomped_H=None, return_H_exp=False,
                            precomped_H_exp=None, dtype=torch.float32):
    """A wrapper around propagation_ASM that applies a Zernike phase correction

    Inputs
    ------
    coeffs: a 1d tensor of Zernike coefficients
    zernike: a precomputed Zernike function basis. Should contain the same
        number of basis functions as number of coeffs, and be the same height
        and width as u_in. Use compute_zernike_basis to compute
    adjoint: if True, propagate then apply zernike. If False, apply then prop

    See propagation_ASM for u_in, feature_size, wavelength, z, linear_conv,
    padtype, return_H, precomped_H, return_H_exp, precomped_H_exp, dtype
    """

    if return_H or return_H_exp or coeffs is None:
        return propagation_ASM(u_in, feature_size, wavelength, z, linear_conv,
                               padtype, return_H, precomped_H, return_H_exp,
                               precomped_H_exp, dtype)

    coeffs = coeffs.reshape(-1, 1, 1)

    if zernike is None:
        # resolution of input field, should be: (num_images, num_channels, height, width, 2)
        zernike = compute_zernike_basis(coeffs.size()[0], u_in.size()[-3:-1])

    if z < 0:
        coeffs = -coeffs

    # create phase
    zernike = combine_zernike_basis(coeffs, zernike)

    # operator order
    if adjoint:
        u_out = propagation_ASM(u_in, feature_size, wavelength, z, linear_conv,
                                padtype, return_H, precomped_H, return_H_exp,
                                precomped_H_exp)
        u_out = utils.mul_complex(zernike, u_out)
    else:
        u_out = utils.mul_complex(zernike, u_in)
        u_out = propagation_ASM(u_out, feature_size, wavelength, z, linear_conv,
                                padtype, return_H, precomped_H, return_H_exp,
                                precomped_H_exp)

    return u_out


def propagation_ASM_zernike_fourier(u_in, feature_size, wavelength, z, linear_conv=True,
                                    padtype='zero', coeffs=None, zernike=None,
                                    return_H=False, precomped_H=None, return_H_exp=False,
                                    precomped_H_exp=None, dtype=torch.float32):
    """A wrapper around propagation_ASM that applies a Zernike phase correction at Fourier plane

    Inputs
    ------
    coeffs: a 1d tensor of Zernike coefficients
    zernike: a precomputed Zernike function basis. Should contain the same
        number of basis functions as number of coeffs, and be the same height
        and width as u_in. Use compute_zernike_basis to compute

    See propagation_ASM for u_in, feature_size, wavelength, z, linear_conv,
    padtype, return_H, precomped_H, return_H_exp, precomped_H_exp, dtype
    """

    if return_H or return_H_exp or coeffs is None:
        return propagation_ASM(u_in, feature_size, wavelength, z, linear_conv,
                               padtype, return_H, precomped_H, return_H_exp,
                               precomped_H_exp, dtype)

    coeffs = coeffs.reshape(-1, 1, 1)

    if zernike is None:
        # resolution of input field, should be: (num_images, num_channels, height, width, 2)
        zernike = compute_zernike_basis(coeffs.size()[0], u_in.size()[-3:-1])

    if z < 0:
        coeffs = -coeffs

    # create phase
    zernike = combine_zernike_basis(coeffs, zernike)
    zernike = utils.ifftshift(zernike)

    precomped_H_new = zernike * precomped_H

    u_out = propagation_ASM(u_in, feature_size, wavelength, z, linear_conv,
                            padtype, return_H, precomped_H_new, return_H_exp,
                            precomped_H_exp)

    return u_out


def combine_zernike_basis(coeffs, basis, return_phase=False):
    """
    Multiplies the Zernike coefficients and basis functions while preserving
    dimensions

    :param coeffs: torch tensor with coeffs, see propagation_ASM_zernike
    :param basis: the output of compute_zernike_basis, must be same length as coeffs
    :param return_phase:
    :return: A Complex64 tensor that combines coeffs and basis.
    """

    if len(coeffs.shape) < 3:
        coeffs = torch.reshape(coeffs, (coeffs.shape[0], 1, 1))

    # combine zernike basis and coefficients
    zernike = (coeffs * basis).sum(0, keepdim=True)

    # shape to [1, len(coeffs), H, W]
    zernike = zernike.unsqueeze(0)

    # convert to Pytorch Complex tensor
    real, imag = utils.polar_to_rect(torch.ones_like(zernike), zernike)
    return torch.complex(real, imag)


def compute_zernike_basis(num_polynomials, field_res, dtype=torch.float32, wo_piston=False):
    """Computes a set of Zernike basis function with resolution field_res

    num_polynomials: number of Zernike polynomials in this basis
    field_res: [height, width] in px, any list-like object
    dtype: torch dtype for computation at different precision
    """

    # size the zernike basis to avoid circular masking
    zernike_diam = int(np.ceil(np.sqrt(field_res[0]**2 + field_res[1]**2)))

    # create zernike functions

    if not wo_piston:
        zernike = zernikeArray(num_polynomials, zernike_diam)
    else:  # 200427 - exclude pistorn term
        idxs = range(2, 2 + num_polynomials)
        zernike = zernikeArray(idxs, zernike_diam)

    zernike = utils.crop_image(zernike, field_res, pytorch=False)

    # convert to tensor and create phase
    zernike = torch.tensor(zernike, dtype=dtype, requires_grad=False)

    return zernike


# =============================================================================
# [CNH-EXT] Fair-comparison propagation interface
#
# The original ``propagation_ASM`` above is retained for official reproduction.
# The default comparison backend below is the same band-limited ASM used by the
# other methods in this repository.  Keeping both implementations in this
# original file makes the directory self-contained and the modification easy to
# audit against the upstream file.
# =============================================================================
PROP_BACKEND = "ours"          # "ours" or "official"
SIGN_CONVENTION = "official"   # reconstruct +z, target-to-SLM -z


def propagation_ASM_comparison(u_in, feature_size, wavelength, z,
                               linear_conv=True, **_):
    """Band-limited ASM used as the common reconstruction ruler.

    This is the repository's original ``ASM_Band_limit`` calculation moved into
    the official CNH propagation file.  For the CNH comparison batch and channel
    are both one, matching the official training code.
    """
    pitch = feature_size[0] if hasattr(feature_size, "__len__") else feature_size
    if not isinstance(z, torch.Tensor):
        z = torch.tensor(z, dtype=torch.float32, device=u_in.device)
    if not isinstance(wavelength, torch.Tensor):
        wavelength = torch.tensor(wavelength, dtype=torch.float32, device=u_in.device)

    height, width = u_in.shape[-2:]
    height_padded, width_padded = height * 2, width * 2
    u0 = 1 / (width_padded * pitch)
    v0 = 1 / (height_padded * pitch)

    yy = torch.arange(-height_padded / 2, height_padded / 2, device=u_in.device)
    xx = torch.arange(-width_padded / 2, width_padded / 2, device=u_in.device)
    v, u = torch.meshgrid(yy * v0, xx * u0, indexing="ij")
    transfer = torch.exp(
        1j * 2 * np.pi / wavelength * z
        * torch.sqrt(1 - (wavelength * u) ** 2 - (wavelength * v) ** 2)
    )

    # axis pairing fixed 2026-09-25: the band limit derived from an axis sampling
    # interval is applied to that same axis, matching prop_v2.ASM_split and the
    # fixed winged_unet/ASM.py (bandlimitx <- dfx, bandlimity <- dfy).
    xlimit = 1 / torch.sqrt((2 * u0 * z) ** 2 + 1) / wavelength
    ylimit = 1 / torch.sqrt((2 * v0 * z) ** 2 + 1) / wavelength
    # original pairing - kept verbatim to reproduce results produced before 2026-09-25
    # xlimit = 1 / torch.sqrt((2 * v0 * z) ** 2 + 1) / wavelength
    # ylimit = 1 / torch.sqrt((2 * u0 * z) ** 2 + 1) / wavelength
    transfer[torch.abs(u) > xlimit] = 0
    transfer[torch.abs(v) > ylimit] = 0

    padded = torch.zeros_like(transfer, dtype=u_in.dtype, device=u_in.device)
    padded[
        height_padded // 2 - height // 2:height_padded // 2 + height // 2,
        width_padded // 2 - width // 2:width_padded // 2 + width // 2,
    ] = u_in

    spectrum = torch.fft.fftshift(torch.fft.fft2(torch.fft.fftshift(padded)))
    propagated = torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.fftshift(spectrum * transfer))
    )
    propagated = propagated[
        height_padded // 2 - height // 2:height_padded // 2 + height // 2,
        width_padded // 2 - width // 2:width_padded // 2 + width // 2,
    ]
    return propagated.unsqueeze(0).unsqueeze(0)


def propagate(field, z, wavelength, pitch, backend=None):
    backend = backend or PROP_BACKEND
    if backend == "ours":
        return propagation_ASM_comparison(
            field, (pitch, pitch), wavelength, z, linear_conv=True
        )
    if backend == "official":
        return propagation_ASM(
            field, (pitch, pitch), wavelength, z,
            linear_conv=True, precomped_H=None,
        )
    raise ValueError(f"unknown propagation backend: {backend!r}")


def propagate_reconstruct(slm_field, z, wavelength, pitch, backend=None):
    sign = 1.0 if SIGN_CONVENTION == "official" else -1.0
    return propagate(slm_field, sign * z, wavelength, pitch, backend=backend)


def propagate_forward(field, z, wavelength, pitch, backend=None):
    sign = -1.0 if SIGN_CONVENTION == "official" else 1.0
    return propagate(field, sign * z, wavelength, pitch, backend=backend)


def make_zone_plate(z, wavelength, pitch, height, width, point_size=2,
                    backend=None):
    """Original CNH point-source zone plate, with runtime conditions."""
    with torch.no_grad():
        point = torch.zeros((1, 1, height, width), dtype=torch.float32)
        if torch.cuda.is_available():
            point = point.cuda()
        half = point_size // 2
        cy, cx = height // 2, width // 2
        point[:, :, cy - half:cy - half + point_size,
              cx - half:cx - half + point_size] = 1.0
        return torch.angle(
            propagate_forward(point, z, wavelength, pitch, backend=backend)
        )


def describe_propagation():
    print(f"PROP_BACKEND={PROP_BACKEND}; SIGN_CONVENTION={SIGN_CONVENTION}")
    print("  ours: shared band-limited ASM; official: upstream propagation_ASM")
