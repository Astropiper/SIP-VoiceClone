#!/usr/bin/env python3
"""NumPy-only counterparts of the accepted band/variation and pause measures."""
import numpy as np

SR = 24000
N_FFT = 768
HOP = 240
LAG = 2
BANDS = ((0, 300), (300, 2000), (2000, 4000), (4000, 8000))


def frames(audio):
    pad = N_FFT // 2
    padded = np.pad(audio, (pad, pad), mode='reflect')
    return np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]


def frame_rms(audio):
    block = frames(audio)
    return np.sqrt(np.mean(block * block, axis=1) + 1e-12)


def active_mask(audio):
    rms = frame_rms(audio)
    if not len(rms):
        return np.zeros(0, dtype=bool)
    top = np.percentile(rms, 80)
    return rms >= max(top * 0.1, 1e-6)


def stft_mag(audio):
    block = frames(audio) * np.hanning(N_FFT).astype(np.float32)
    return np.abs(np.fft.rfft(block, n=N_FFT, axis=1)).T


def band_props(mag, mask):
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    if mask.sum() == 0:
        return {f'{lo}-{hi}': float('nan') for lo, hi in BANDS}
    power = mag[:, mask] ** 2
    total = np.zeros(mask.sum(), dtype=np.float64)
    parts = {}
    for lo, hi in BANDS:
        part = power[(freqs >= lo) & (freqs < hi)].sum(axis=0)
        parts[(lo, hi)] = part
        total += part
    return {f'{lo}-{hi}': float(np.mean(part / np.maximum(total, 1e-20))) for (lo, hi), part in parts.items()}


def temporal_variation(mag, mask, band):
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    sel = (freqs >= band[0]) & (freqs < band[1])
    if sel.sum() == 0:
        return float('nan')
    logmag = 20 * np.log10(np.maximum(mag[sel], 1e-8))
    logmag = logmag - logmag.mean(axis=0, keepdims=True)
    left = np.arange(logmag.shape[1] - LAG)

    keep = mask[left] & mask[left + LAG]
    if keep.sum() == 0:
        return float('nan')
    diff = np.abs(logmag[:, left + LAG] - logmag[:, left])
    return float(np.mean(diff[:, keep]))


def runs(mask, minimum):
    out = np.zeros_like(mask, dtype=bool)
    start = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start >= minimum:
                out[start:index] = True
            start = None
    if start is not None and len(mask) - start >= minimum:
        out[start:] = True
    return out


rms_frames = frame_rms
