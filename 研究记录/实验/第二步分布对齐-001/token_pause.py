#!/usr/bin/env python3
"""B + time-stretch + original pause beds at token boundaries."""
from __future__ import annotations

import json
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
SUMMARY = ROOT / '实验/第二步时长续训-T32-001/stretch-b/summary.json'
OUT = ROOT / '实验/第二步时长续训-T32-001/token-pause'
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


def fade(wave, ms=12):
    n = min(len(wave), int(0.001 * ms * 24000))
    if n <= 1:
        return wave
    win = np.hanning(2 * n)[:n]
    wave = wave.copy()
    wave[:n] *= win
    wave[-n:] *= win[::-1]
    return wave


def min_energy_point(wave, at, sr=24000, search=0.06):
    frame = int(0.020 * sr)
    hop = int(0.010 * sr)
    lo = max(0, at - int(search * sr))
    hi = min(len(wave), at + int(search * sr))
    if hi - lo < frame:
        return at
    values = np.lib.stride_tricks.sliding_window_view(wave[lo:hi], frame)[::hop]
    rms = np.sqrt(np.mean(np.square(values, dtype=np.float64), axis=1))
    return lo + int(np.argmin(rms)) * hop + frame // 2


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b, _ = librosa.load(B, sr=24000, mono=True)
    orig, _ = librosa.load(ORIGINAL, sr=24000, mono=True)
    pauses = pauses_of(orig, 24000)
    beds_all = [orig[int(round(a * 24000)):int(round(e * 24000))] for a, e in pauses]
    # Drop the 0.11 s fragment; use the five longest natural pauses in order.
    beds = [bed for bed in beds_all if len(bed) / 24000 >= 0.15]
    beds = beds[:5]
    print('beds', [round(len(x) / 24000, 3) for x in beds], flush=True)
    cuts = json.load(open(SUMMARY))['cut_samples']
    rows = []
    for speed in (1.25, 1.3):
        with tempfile.TemporaryDirectory() as tmp:
            stretched_path = Path(tmp) / 'stretched.wav'
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                            '-i', str(B), '-filter:a', f'atempo={1.0 / speed:.6f}',
                            '-ac', '1', str(stretched_path)], check=True)
            stretched, _ = sf.read(stretched_path, dtype='float32', always_2d=False)
        stretched = np.asarray(stretched, dtype=np.float32)
        scale = len(stretched) / len(b)
        positions = [min_energy_point(stretched, int(round(c * scale))) for c in cuts]
        audio = stretched.copy()
        for at, bed in sorted(zip(positions, beds), key=lambda x: x[0], reverse=True):
            at = min(len(audio), max(0, at))
            audio = np.concatenate([audio[:at], fade(bed.astype(np.float32)), audio[at:]])
        path = OUT / f'b-token-origpauses-speed{speed}.wav'
        sf.write(path, np.clip(audio, -1, 1), 24000, subtype='PCM_16')
        m = rt.pause_metrics(path, rt.PAUSE_MIN_S)
        rows.append({'speed': speed, 'seconds': len(audio) / 24000,
                     'pause_count': m['pause_count'], 'pause_ratio': m['pause_ratio'],
                     'pauses_s': m['pauses_s'], 'positions_s': [round(p / 24000, 3) for p in positions]})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    (OUT / 'summary.json').write_text(json.dumps({
        'beds_s': [round(len(x) / 24000, 4) for x in beds],
        'results': rows}, ensure_ascii=False, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
