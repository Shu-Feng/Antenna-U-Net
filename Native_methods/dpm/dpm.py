"""One-step double-phase amplitude encoding."""

import time

import torch


def dpm(target_amp, target_phase, propagator):
    """Back-propagate the target field and encode it as a checkerboard phase."""
    if target_phase is None:
        target_phase = torch.zeros_like(target_amp)

    if target_amp.is_cuda:
        torch.cuda.synchronize(target_amp.device)
    start = time.perf_counter()
    target_field = make_target_field(target_amp, target_phase)
    slm_phase = encode_double_phase(propagator(target_field))
    if target_amp.is_cuda:
        torch.cuda.synchronize(target_amp.device)
    return slm_phase, (time.perf_counter() - start) * 1000.0


def make_target_field(amplitude, phase):
    return torch.complex(amplitude * torch.cos(phase), amplitude * torch.sin(phase))


def encode_double_phase(field):
    """Encode the complex field using the reference MATLAB DPMP_C2POZ rule."""
    amplitude = torch.abs(field)
    amplitude_max = torch.amax(amplitude, dim=(-2, -1), keepdim=True)
    amplitude = (amplitude / amplitude_max.clamp_min(
        torch.finfo(amplitude.dtype).eps
    )).clamp(0.0, 1.0)
    phase = torch.remainder(torch.angle(field), 2.0 * torch.pi)
    delta = torch.acos(amplitude)

    # MATLAB's even (row + column) parity also holds after zero-based indexing.
    encoded = (phase - delta).clone()
    encoded[..., ::2, ::2] = (phase + delta)[..., ::2, ::2]
    encoded[..., 1::2, 1::2] = (phase + delta)[..., 1::2, 1::2]
    return torch.remainder(encoded, 2.0 * torch.pi) - torch.pi
