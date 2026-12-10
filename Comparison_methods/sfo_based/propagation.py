"""Selectable ASM backends for the standalone original-SFO patch."""

import os

import torch

from ASM import ASM_Band_limit
from prop_v2 import ASM_split


# Set SFO_PATCH_ASM_BACKEND=user|original before launching train/load.
ASM_BACKEND = os.environ.get("SFO_PATCH_ASM_BACKEND", "user").strip().lower()
if ASM_BACKEND not in {"user", "original"}:
    raise ValueError("SFO_PATCH_ASM_BACKEND must be 'user' or 'original'.")

_ACTIVE_CONDITION = None
_ORIGINAL_ASM_CACHE = {}


def get_backend():
    return ASM_BACKEND


def _original_asm(wavelength_nm, pitch_mm, height, width, device):
    global _ACTIVE_CONDITION, _ORIGINAL_ASM_CACHE
    condition = (str(device), float(wavelength_nm), float(pitch_mm))
    if condition != _ACTIVE_CONDITION:
        _ORIGINAL_ASM_CACHE.clear()
        _ACTIVE_CONDITION = condition

    key = (int(height), int(width))
    if key not in _ORIGINAL_ASM_CACHE:
        _ORIGINAL_ASM_CACHE[key] = ASM_split(
            wavelength=float(wavelength_nm),
            res=(int(height), int(width)),
            roi=(int(height), int(width)),
            pitch=float(pitch_mm),
        ).to(device)
    return _ORIGINAL_ASM_CACHE[key]


def propagate_amplitude_phase(
    amplitude,
    phase,
    distance_mm,
    wavelength_nm,
    pitch_mm,
    *,
    purpose,
    operator=None,
):
    """Return a complex propagated field, retaining each backend's units."""
    if amplitude.ndim == 3:
        amplitude = amplitude.unsqueeze(1)
    if phase.ndim == 3:
        phase = phase.unsqueeze(1)
    if amplitude.ndim != 4 or phase.shape != amplitude.shape:
        raise ValueError("amplitude and phase must have matching [B, 1, H, W] shapes.")

    if ASM_BACKEND == "user":
        outputs = []
        for index in range(amplitude.shape[0]):
            field = torch.complex(
                amplitude[index, 0] * torch.cos(phase[index, 0]),
                amplitude[index, 0] * torch.sin(phase[index, 0]),
            )
            outputs.append(
                ASM_Band_limit(
                    field,
                    float(distance_mm) * 1e-3,
                    float(wavelength_nm) * 1e-9,
                    float(pitch_mm) * 1e-3,
                    bandlimit="limit",
                    cut="cut",
                )
            )
        return torch.cat(outputs, dim=0)

    if purpose not in {"center", "reconstruction"}:
        raise ValueError("purpose must be 'center' or 'reconstruction'.")
    if operator is None:
        operator = _original_asm(
            wavelength_nm,
            pitch_mm,
            amplitude.shape[-2],
            amplitude.shape[-1],
            amplitude.device,
        )
    else:
        operator = operator.to(amplitude.device)
    operator.apply_constraint = purpose == "reconstruction"

    distance = torch.full(
        (amplitude.shape[0], 1),
        float(distance_mm),
        dtype=amplitude.dtype,
        device=amplitude.device,
    )
    real, imag, _ = operator(amplitude, phase, distance)
    return torch.complex(real, imag)


def propagate_phase(phase, distance_mm, wavelength_nm, pitch_mm):
    amplitude = torch.ones_like(phase)
    field = propagate_amplitude_phase(
        amplitude,
        phase,
        distance_mm,
        wavelength_nm,
        pitch_mm,
        purpose="reconstruction",
    )
    return torch.abs(field)
