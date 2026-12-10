"""Amplitude-domain optimization and intensity fitting for ASM-MTP SGD."""

import numpy as np

EPS_SINGLE = float(np.finfo(np.float32).eps)


def fit_intensity(recon_raw, target):
    factor = (recon_raw * target).sum() / (recon_raw.square().sum() + EPS_SINGLE)
    return factor * recon_raw


def smooth_amplitude(intensity):
    # Equivalent to sqrt(I + 1e-8) - 1e-4, without cancellation near zero.
    return intensity / ((intensity + 1e-8).sqrt() + 1e-4)


def amplitude_mse(recon_intensity, target_amplitude):
    recon_amp = smooth_amplitude(recon_intensity)
    gain = (recon_amp * target_amplitude).sum() / (recon_amp.square().sum() + EPS_SINGLE)
    return (gain * recon_amp - target_amplitude).square().mean()
