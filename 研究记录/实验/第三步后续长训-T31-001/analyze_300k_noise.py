#!/usr/bin/env python3
"""Compare low-energy noise of 300k continuation against A185k on the 32-clip diagnostic."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path('/data/wsl/语音信息合成')
NEW = ROOT / '实验/第三步后续长训-T31-001'
OLD = ROOT / '实验/第三步扩量长训-T29-001'
PRED = {
    'old100k': OLD / 'score/fusion-expanded-diagnostic',
    'A185k': NEW / 'score/200k-natural-diagnostic',
    'A290k': NEW / 'score/300k-extendA-best-diagnostic',
    'A300k': NEW / 'score/300k-extendA-last-diagnostic',
}


def key(row):
    return hashlib.sha256(str(Path(row['audio']).resolve()).encode()).hexdigest()


def load(path):
    wave, rate = sf.read(path, dtype='float32', always_2d=True)
    if rate != 24000 or wave.shape[1] != 1:
        raise ValueError(path)
    return wave[:, 0]


def frames(wave, size=1024, hop=256):
    pad = size // 2
    x = np.pad(wave, (pad, pad), mode='reflect')
    return np.lib.stride_tricks.sliding_window_view(x, size)[::hop]


def rms(wave):
    return np.sqrt(np.mean(frames(wave).astype(np.float64) ** 2, axis=1) + 1e-20)


def flat(wave, lo, hi):
    spec = np.abs(np.fft.rfft(frames(wave) * np.hanning(1024), axis=1)) ** 2 + 1e-20
    freq = np.fft.rfftfreq(1024, 1 / 24000)
    band = spec[:, (freq >= lo) & (freq < hi)]
    return np.exp(np.mean(np.log(band), axis=1)) / np.mean(band, axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (NEW / 'split/diagnostic.jsonl').read_text().splitlines() if line.strip()]
    clips = []
    for row in rows:
        ident = key(row)
        orig = load(OLD / 'score/fusion-expanded-diagnostic' / f'{ident}-original.wav')
        ref = load(OLD / 'score/fusion-expanded-diagnostic' / f'{ident}-reference.wav')
        preds = {name: load(directory / f'{ident}-prediction.wav') for name, directory in PRED.items()}
        length = min([len(orig), len(ref), *[len(w) for w in preds.values()]])
        orig, ref = orig[:length], ref[:length]
        preds = {name: w[:length] for name, w in preds.items()}
        energy = rms(orig)
        low = energy <= np.quantile(energy, .30)
        high = energy >= np.quantile(energy, .70)
        fr = flat(ref, 4000, 8000)
        count = min(len(energy), len(fr))
        energy, fr = energy[:count], fr[:count]
        low, high = low[:count], high[:count]
        item = {'index': len(clips) + 1, 'key': ident, 'duration_s': row['duration_s'],
                'quiet_rms_db': float(20 * np.log10(np.median(energy[low]) + 1e-12))}
        for name, wave in preds.items():
            fp = flat(wave, 4000, 8000)[:count]
            d = fp - fr
            item[name] = {'low': float(np.median(d[low])), 'high': float(np.median(d[high]))}
        clips.append(item)

    summary = {'clips': len(clips)}
    for name in PRED:
        summary[name] = {
            'median_low_delta_flat4': float(np.median([c[name]['low'] for c in clips])),
            'median_high_delta_flat4': float(np.median([c[name]['high'] for c in clips])),
        }
    summary['A290k']['low_change_vs_A185k'] = summary['A290k']['median_low_delta_flat4'] - summary['A185k']['median_low_delta_flat4']
    summary['A300k']['low_change_vs_A185k'] = summary['A300k']['median_low_delta_flat4'] - summary['A185k']['median_low_delta_flat4']
    args.out.write_text(json.dumps({'summary': summary, 'clips': clips}, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
