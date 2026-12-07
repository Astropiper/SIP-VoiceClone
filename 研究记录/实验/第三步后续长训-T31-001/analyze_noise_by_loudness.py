#!/usr/bin/env python3
"""Frame-level loudness split for the 8-clip noise page.

Compares predicted Mel (old100k / A185k) against the real-Mel Vocos control
in low-energy vs high-energy frames of the original. The user reported that
"滋滋" is less obvious when the voice is loud; this script tests whether the
prediction/control difference is concentrated in low-energy frames.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path('/data/wsl/语音信息合成')
NEW = ROOT / '实验/第三步后续长训-T31-001'
OLD = ROOT / '实验/第三步扩量长训-T29-001'


def load(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype='float32', always_2d=True)
    if rate != 24000 or wave.shape[1] != 1:
        raise ValueError(f'Expected 24 kHz mono: {path}')
    return wave[:, 0]


def frames(wave: np.ndarray, size: int = 1024, hop: int = 256) -> np.ndarray:
    pad = size // 2
    x = np.pad(wave, (pad, pad), mode='reflect')
    return np.lib.stride_tricks.sliding_window_view(x, size)[::hop]


def frame_rms(wave: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(frames(wave).astype(np.float64) ** 2, axis=1) + 1e-20)


def band_flatness(wave: np.ndarray, lo: int, hi: int) -> np.ndarray:
    spec = np.abs(np.fft.rfft(frames(wave) * np.hanning(1024), axis=1)) ** 2 + 1e-20
    freq = np.fft.rfftfreq(1024, 1 / 24000)
    band = spec[:, (freq >= lo) & (freq < hi)]
    return np.exp(np.mean(np.log(band), axis=1)) / np.mean(band, axis=1)


def band_db(wave: np.ndarray, lo: int, hi: int) -> np.ndarray:
    spec = np.abs(np.fft.rfft(frames(wave) * np.hanning(1024), axis=1)) ** 2 + 1e-20
    freq = np.fft.rfftfreq(1024, 1 / 24000)
    band = spec[:, (freq >= lo) & (freq < hi)]
    return 10 * np.log10(np.mean(band, axis=1) + 1e-20)


def db(value: float) -> float:
    return float(20 * math.log10(max(value, 1e-12)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ratings', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    answers = json.loads((NEW / '滋滋盲听答案.json').read_text())
    ratings = {v['index']: v for v in json.loads(args.ratings.read_text())['votes']}
    clips = []
    for clip in answers['clips']:
        index = clip['index']
        ident = clip['key']
        mapping = clip['mapping']
        old = load(OLD / 'score/fusion-expanded-diagnostic' / f'{ident}-prediction.wav')
        a = load(NEW / 'score/200k-natural-diagnostic' / f'{ident}-prediction.wav')
        ref = load(OLD / 'score/fusion-expanded-diagnostic' / f'{ident}-reference.wav')
        orig = load(OLD / 'score/fusion-expanded-diagnostic' / f'{ident}-original.wav')

        length = min(len(orig), len(ref), len(old), len(a))
        orig, ref, old, a = orig[:length], ref[:length], old[:length], a[:length]
        energy = frame_rms(orig)
        low_cut, high_cut = np.quantile(energy, [0.30, 0.70])
        low = energy <= low_cut
        high = energy >= high_cut

        flat_ref = band_flatness(ref, 4000, 8000)
        flat_old = band_flatness(old, 4000, 8000)
        flat_a = band_flatness(a, 4000, 8000)
        count = min(len(energy), len(flat_ref), len(flat_old), len(flat_a))
        energy, flat_ref, flat_old, flat_a = energy[:count], flat_ref[:count], flat_old[:count], flat_a[:count]
        low, high = low[:count], high[:count]
        delta_old = flat_old - flat_ref
        delta_a = flat_a - flat_ref

        hf_ref = band_db(ref, 4000, 8000)[:count]
        hf_old = band_db(old, 4000, 8000)[:count]
        hf_a = band_db(a, 4000, 8000)[:count]

        old_noise = int(ratings[index]['noise_甲' if mapping['甲'] == 'old100k' else 'noise_乙'])
        a_noise = int(ratings[index]['noise_甲' if mapping['甲'] == 'A185k' else 'noise_乙'])
        clips.append({
            'index': index,
            'key': ident,
            'duration_s': clip['duration_s'],
            'mapping': mapping,
            'noise_old': old_noise,
            'noise_A': a_noise,
            'vote': ratings[index]['vote'],
            'pause_fraction_below_-40db': float(np.mean(energy < 0.01)),
            'quiet_frame_rms_db': db(float(np.median(energy[low]))),
            'loud_frame_rms_db': db(float(np.median(energy[high]))),
            'low_flat4_ref': float(np.median(flat_ref[low])),
            'low_flat4_old': float(np.median(flat_old[low])),
            'low_flat4_A': float(np.median(flat_a[low])),
            'high_flat4_ref': float(np.median(flat_ref[high])),
            'high_flat4_old': float(np.median(flat_old[high])),
            'high_flat4_A': float(np.median(flat_a[high])),
            'low_delta_flat4_old': float(np.median(delta_old[low])),
            'high_delta_flat4_old': float(np.median(delta_old[high])),
            'low_delta_flat4_A': float(np.median(delta_a[low])),
            'high_delta_flat4_A': float(np.median(delta_a[high])),
            'low_hf4_8_ref_db': float(np.median(hf_ref[low])),
            'low_hf4_8_old_db': float(np.median(hf_old[low])),
            'low_hf4_8_A_db': float(np.median(hf_a[low])),
        })

    summary = {
        'clips': len(clips),
        'median_low_delta_flat4_old': float(np.median([c['low_delta_flat4_old'] for c in clips])),
        'median_high_delta_flat4_old': float(np.median([c['high_delta_flat4_old'] for c in clips])),
        'median_low_delta_flat4_A': float(np.median([c['low_delta_flat4_A'] for c in clips])),
        'median_high_delta_flat4_A': float(np.median([c['high_delta_flat4_A'] for c in clips])),
        'mean_noise_old': float(np.mean([c['noise_old'] for c in clips])),
        'mean_noise_A': float(np.mean([c['noise_A'] for c in clips])),
        'votes': {v: sum(1 for c in clips if c['vote'] == v) for v in ['甲', '乙', 'tie', 'bad']},
    }
    args.out.write_text(json.dumps({'summary': summary, 'clips': clips}, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print('idx  lowΔold highΔold lowΔA highΔA  rating old/A  pause%  quietRMS', flush=True)
    for c in clips:
        print(f"{c['index']:>3}  {c['low_delta_flat4_old']:+.4f}  {c['high_delta_flat4_old']:+.4f}  "
              f"{c['low_delta_flat4_A']:+.4f}  {c['high_delta_flat4_A']:+.4f}  "
              f"{c['noise_old']}/{c['noise_A']}  {c['pause_fraction_below_-40db']*100:.0f}  "
              f"{c['quiet_frame_rms_db']:.1f}", flush=True)


if __name__ == '__main__':
    main()
