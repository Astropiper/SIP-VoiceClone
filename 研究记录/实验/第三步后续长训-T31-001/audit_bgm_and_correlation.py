#!/usr/bin/env python3
"""Audit residual BGM in training data and correlate source music with output noise.

Two questions:
1. Are training clips actually clean of BGM/singing? Sample training manifests and
   run the same FireRedVAD/AED used by the data filter.
2. Does source BGM/source flatness explain the prediction noise? Correlate the
   32 diagnostic clips' AED music/singing and source flatness with the A185k
   low-energy 4-8 kHz flatness delta.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path('/data/wsl/语音信息合成')
NEW = ROOT / '实验/第三步后续长训-T31-001'
OLD = ROOT / '实验/第三步扩量长训-T29-001'
sys.path.insert(0, str(ROOT / '程序/UCAS-Speech-Dataset'))
from voicedata.adapters.aed import FireRedAedAdapter


class Config:
    def model_dir(self, _='aed'):
        return ROOT / '程序/UCAS-Speech-Dataset/models/FireRedVAD/AED'

    def device(self):
        return 'cpu'

    def get(self, _key, default):
        return default


def key(row):
    return hashlib.sha256(str(Path(row['audio']).resolve()).encode()).hexdigest()


def read16k(path):
    wave, rate = sf.read(path, dtype='float32', always_2d=True)
    wave = wave[:, 0]
    if rate != 16000:
        wave = resample_poly(wave, 16000, rate)
    pcm = np.clip(wave, -1, 1)
    return (pcm * 32767).astype(np.int16)


def flat(wave, lo=4000, hi=8000, size=1024, hop=256):
    pad = size // 2
    x = np.pad(wave, (pad, pad), mode='reflect')
    fr = np.lib.stride_tricks.sliding_window_view(x, size)[::hop]
    spec = np.abs(np.fft.rfft(fr * np.hanning(size), axis=1)) ** 2 + 1e-20
    freq = np.fft.rfftfreq(size, 1 / 24000)
    band = spec[:, (freq >= lo) & (freq < hi)]
    return np.exp(np.mean(np.log(band), axis=1)) / np.mean(band, axis=1)


def rms(wave):
    pad = 512
    x = np.pad(wave, (pad, pad), mode='reflect')
    fr = np.lib.stride_tricks.sliding_window_view(x, 1024)[::256]
    return np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1) + 1e-20)


def spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sample', type=int, default=500)
    args = parser.parse_args()
    aed = FireRedAedAdapter(Config())
    aed.load()

    train_rows = [json.loads(line) for line in (NEW / 'expand-6000/train-expanded.jsonl').read_text().splitlines() if line.strip()]
    rng = random.Random(31)
    sample = rng.sample(train_rows, min(args.sample, len(train_rows)))
    train_stats = []
    for row in sample:
        probs = aed.frame_probs(read16k(row['audio']))
        train_stats.append({
            'music': float(np.mean(probs[:, 1])),
            'singing': float(np.mean(probs[:, 2])),
            'speech': float(np.mean(probs[:, 0])),
            'music_max_frame': float(np.max(probs[:, 1])),
            'singing_max_frame': float(np.max(probs[:, 2])),
        })

    def summarize(values):
        arr = np.asarray(values)
        return {'median': float(np.median(arr)), 'p90': float(np.quantile(arr, .90)),
                'max': float(np.max(arr)), 'mean': float(np.mean(arr))}

    train_summary = {
        'clips': len(train_stats),
        'music': summarize([r['music'] for r in train_stats]),
        'singing': summarize([r['singing'] for r in train_stats]),
        'speech': summarize([r['speech'] for r in train_stats]),
        'clips_music_mean_ge_0.1': int(sum(r['music'] >= .1 for r in train_stats)),
        'clips_singing_mean_ge_0.1': int(sum(r['singing'] >= .1 for r in train_stats)),
        'clips_music_or_singing_mean_ge_0.1': int(sum(max(r['music'], r['singing']) >= .1 for r in train_stats)),
        'clips_music_max_frame_ge_0.5': int(sum(r['music_max_frame'] >= .5 for r in train_stats)),
        'clips_singing_max_frame_ge_0.5': int(sum(r['singing_max_frame'] >= .5 for r in train_stats)),
    }

    noise = {c['key']: c for c in json.loads((NEW / '300k噪声对比.json').read_text())['clips']}
    diag = [json.loads(line) for line in (NEW / 'split/diagnostic.jsonl').read_text().splitlines() if line.strip()]
    rows = []
    for row in diag:
        ident = key(row)
        if ident not in noise:
            continue
        probs = aed.frame_probs(read16k(row['audio']))
        music = float(np.mean(probs[:, 1]))
        singing = float(np.mean(probs[:, 2]))
        orig = sf.read(OLD / 'score/fusion-expanded-diagnostic' / f'{ident}-original.wav', dtype='float32', always_2d=True)[0][:, 0]
        f = flat(orig)
        e = rms(orig)
        n = min(len(f), len(e))
        low = e[:n] <= np.quantile(e[:n], .30)
        source_flat_low = float(np.median(f[:n][low]))
        rows.append({'key': ident, 'music': music, 'singing': singing, 'speech': float(np.mean(probs[:, 0])),
                     'source_flat4_8_low': source_flat_low,
                     'low_delta_A185k': float(noise[ident]['A185k']['low'])})
    for name, values in [('music', [r['music'] for r in rows]),
                         ('singing', [r['singing'] for r in rows]),
                         ('speech', [r['speech'] for r in rows]),
                         ('source_flat4_8_low', [r['source_flat4_8_low'] for r in rows])]:
        y = np.asarray([r['low_delta_A185k'] for r in rows])
        x = np.asarray(values)
        print(name, 'pearson', float(np.corrcoef(x, y)[0, 1]), 'spearman', spearman(x, y), flush=True)

    correlations = {}
    for name in ['music', 'singing', 'speech', 'source_flat4_8_low']:
        x = np.asarray([r[name] for r in rows])
        y = np.asarray([r['low_delta_A185k'] for r in rows])
        correlations[name] = {'pearson': float(np.corrcoef(x, y)[0, 1]), 'spearman': spearman(x, y)}
    result = {'training_sample': train_summary,
              'diagnostic_correlations': correlations,
              'diagnostic_rows': rows}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'training_sample': train_summary, 'correlations': correlations}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
