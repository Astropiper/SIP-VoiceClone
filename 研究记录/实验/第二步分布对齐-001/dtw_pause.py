#!/usr/bin/env python3
"""B + time-stretch + original pause templates placed by DTW."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path('/data/wsl/语音信息合成')
sys.path.insert(0, str(ROOT / '实验/第二步四路对照-001/code'))
import run_four_tracks as rt  # noqa: E402

CASE = 'ac027f5198b56c5f'
B = ROOT / '实验/第二步时长续训-T32-001/stretch-b/b-nopause.wav'
OUT = ROOT / '实验/第二步时长续训-T32-001/dtw-pause'
ORIGINAL = None
for line in (ROOT / '实验/整句续练对照-001/cases.jsonl').read_text().splitlines():
    row = json.loads(line)
    if row['segment_id'] == CASE:
        ORIGINAL = Path(row['audio'])
        break


def pauses_of(y, sr):
    energies, step = rt.frame_rms(y, sr)
    db = 20.0 * np.log10(np.maximum(energies, 1e-12))
    threshold = max(float(np.percentile(db, 95)) - rt.PAUSE_REL_DB, rt.PAUSE_FLOOR_DB)
    voiced = db > threshold
    idx = np.flatnonzero(voiced)
    out = []
    start = None
    for i in range(int(idx[0]), int(idx[-1]) + 1):
        if not voiced[i] and start is None:
            start = i
        elif voiced[i] and start is not None:
            a, b = start * step, i * step
            if b - a >= 0.10:
                out.append((a, b))
            start = None
    return out


def fade(wave, ms=10):
    n = min(len(wave), int(0.001 * ms * 24000))
    if n <= 1:
        return wave
    win = np.hanning(2 * n)[:n]
    wave = wave.copy()
    wave[:n] *= win
    wave[-n:] *= win[::-1]
    return wave


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b, sr = librosa.load(B, sr=24000, mono=True)
    orig, _ = librosa.load(ORIGINAL, sr=24000, mono=True)
    pauses = pauses_of(orig, 24000)
    print('pause intervals', [(round(a, 3), round(b, 3), round(b - a, 3)) for a, b in pauses], flush=True)
    # DTW in MFCC space: map original time -> B time.
    mb = librosa.feature.mfcc(y=b.astype(np.float32), sr=24000, n_mfcc=20, hop_length=240)
    mo = librosa.feature.mfcc(y=orig.astype(np.float32), sr=24000, n_mfcc=20, hop_length=240)
    _, wp = librosa.sequence.dtw(X=mb, Y=mo, metric='cosine')
    wp = wp[::-1]
    j = wp[:, 1]
    i = wp[:, 0]
    order = np.argsort(j)
    j, i = j[order], i[order]
    # average duplicate original frames
    uj, inv = np.unique(j, return_inverse=True)
    ui = np.zeros_like(uj, dtype=np.float64)
    counts = np.zeros_like(uj, dtype=np.float64)
    np.add.at(ui, inv, i)
    np.add.at(counts, inv, 1)
    ui /= np.maximum(counts, 1)
    b_frame_for_j = np.interp(np.arange(mo.shape[1]), uj, ui)
    rows = []
    for speed in (1.25, 1.3):
        with tempfile.TemporaryDirectory() as tmp:
            stretched_path = Path(tmp) / 'stretched.wav'
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                            '-i', str(B), '-filter:a', f'atempo={1.0 / speed:.6f}',
                            '-ac', '1', str(stretched_path)], check=True)
            stretched, _ = sf.read(stretched_path, dtype='float32', always_2d=False)
        stretched = np.asarray(stretched, dtype=np.float32)
        # stretch factor in samples per original sample
        scale = len(stretched) / len(b)
        positions = []
        beds = []
        for a, b_end in pauses:
            j0 = int(round(a / 0.01))
            j1 = int(round(b_end / 0.01))
            j0 = min(max(j0, 0), len(b_frame_for_j) - 1)
            j1 = min(max(j1, j0 + 1), len(b_frame_for_j))
            bf = float(np.median(b_frame_for_j[j0:j1]))
            positions.append(int(round(bf * 240 * scale)))
            bed = orig[int(round(a * 24000)):int(round(b_end * 24000))]
            beds.append(fade(bed.astype(np.float32), 12))
        audio = stretched.copy()
        for at, bed in sorted(zip(positions, beds), key=lambda x: x[0], reverse=True):
            at = min(len(audio), max(0, at))
            audio = np.concatenate([audio[:at], bed, audio[at:]])
        path = OUT / f'b-dtw-origpauses-speed{speed}.wav'
        sf.write(path, np.clip(audio, -1, 1), 24000, subtype='PCM_16')
        m = rt.pause_metrics(path, rt.PAUSE_MIN_S)
        rows.append({'speed': speed, 'seconds': len(audio) / 24000,
                     'pause_count': m['pause_count'], 'pause_ratio': m['pause_ratio'],
                     'pauses_s': m['pauses_s'], 'positions_s': [round(p / 24000, 3) for p in positions]})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    (OUT / 'summary.json').write_text(json.dumps({
        'original_pauses': [{'start': round(a, 3), 'end': round(b, 3), 'duration': round(b - a, 3)} for a, b in pauses],
        'results': rows}, ensure_ascii=False, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
