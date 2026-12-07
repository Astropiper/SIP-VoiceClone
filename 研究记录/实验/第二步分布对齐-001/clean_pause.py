#!/usr/bin/env python3
"""B time-stretch with clean pauses taken from B's own quiet segment."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path('/data/wsl/语音信息合成')
sys.path.insert(0, str(ROOT / '实验/第二步四路对照-001/code'))
import run_four_tracks as rt  # noqa: E402

B = ROOT / '实验/第二步时长续训-T32-001/stretch-b/b-nopause.wav'
SUMMARY = ROOT / '实验/第二步时长续训-T32-001/stretch-b/summary.json'
OUT = ROOT / '实验/第二步时长续训-T32-001/clean-pause'


def fade(wave, ms=15):
    n = min(len(wave), int(0.001 * ms * 24000))
    if n <= 1:
        return wave
    win = np.hanning(2 * n)[:n]
    wave = wave.copy()
    wave[:n] *= win
    wave[-n:] *= win[::-1]
    return wave


def quiet_bed(b, seconds=0.16):
    """Quietest window away from the leading/trailing edges."""
    sr = 24000
    lo, hi = int(0.8 * sr), len(b) - int(0.2 * sr)
    win = int(seconds * sr)
    hop = int(0.01 * sr)
    best, best_at = None, lo
    for at in range(lo, max(lo + 1, hi - win), hop):
        rms = float(np.sqrt(np.mean(b[at:at + win].astype(np.float64) ** 2)))
        if best is None or rms < best:
            best, best_at = rms, at
    bed = b[best_at:best_at + win].astype(np.float32)
    print('bed_at', round(best_at / sr, 3), 'rms_db', round(20 * np.log10(max(best, 1e-12)), 1), flush=True)
    return bed


def tile(bed, seconds):
    need = int(round(seconds * 24000))
    if need <= 0:
        return np.zeros(0, dtype=np.float32)
    if len(bed) >= need:
        start = (len(bed) - need) // 2
        return fade(bed[start:start + need].copy(), 15)
    out = bed.copy()
    while len(out) < need:
        out = np.concatenate([out[:-240], bed[240:]])  # 10 ms overlap
    out = out[:need]
    return fade(out, 15)


def min_point(wave, at, search=0.03):
    sr, frame, hop = 24000, 480, 240
    lo = max(0, at - int(search * sr))
    hi = min(len(wave), at + int(search * sr))
    if hi - lo < frame:
        return at
    values = np.lib.stride_tricks.sliding_window_view(wave[lo:hi], frame)[::hop]
    rms = np.sqrt(np.mean(np.square(values, dtype=np.float64), axis=1))
    return lo + int(np.argmin(rms)) * hop + frame // 2


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    b, _ = sf.read(B, dtype='float32', always_2d=False)
    b = np.asarray(b, dtype=np.float32)
    bed = quiet_bed(b)
    cuts = json.load(open(SUMMARY))['cut_samples']
    rows = []
    for speed in (1.25, 1.3):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'in.wav'
            dst = Path(tmp) / 'out.wav'
            sf.write(src, b, 24000, subtype='PCM_16')
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                            '-i', str(src), '-filter:a', f'atempo={1.0 / speed:.6f}',
                            '-ac', '1', str(dst)], check=True)
            stretched, _ = sf.read(dst, dtype='float32', always_2d=False)
        stretched = np.asarray(stretched, dtype=np.float32)
        scale = len(stretched) / len(b)
        positions = [int(round(c * scale)) for c in cuts]
        for gap in (0.0, 0.15, 0.30, 0.45):
            audio = stretched.copy()
            if gap > 0:
                pause = tile(bed, gap)
                for at in sorted(positions, reverse=True):
                    at = min(len(audio), max(0, at))
                    audio = np.concatenate([fade(audio[:at], 15), pause, fade(audio[at:], 15)])
            path = OUT / f'b-clean-speed{speed}-gap{gap:.2f}.wav'
            sf.write(path, np.clip(audio, -1, 1), 24000, subtype='PCM_16')
            m = rt.pause_metrics(path, rt.PAUSE_MIN_S)
            rows.append({'speed': speed, 'gap': gap, 'seconds': len(audio) / 24000,
                         'pause_count': m['pause_count'], 'pause_ratio': m['pause_ratio'],
                         'pauses_s': m['pauses_s'], 'positions_s': [round(p / 24000, 3) for p in positions]})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    (OUT / 'summary.json').write_text(json.dumps({'results': rows}, ensure_ascii=False, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
