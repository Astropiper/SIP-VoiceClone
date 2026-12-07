#!/usr/bin/env python3
"""Prefix-conditioned clause generation + natural pause beds.

Each clause is generated with all preceding text as context, cut only at its
own token end, then waveform-stretched and joined with real pause templates.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path('/data/wsl/语音信息合成')
sys.path[:0] = [str(ROOT / '实验/第二步大数据探索-T28-001/code'),
                str(ROOT / '实验/新二续练-T23-001'),
                str(ROOT / '实验/第二步开发试跑-YxdwIB'),
                str(ROOT / '实验/整句续练对照-001'),
                str(ROOT / '程序/SIP-VoiceClone'),
                str(ROOT / '实验/第二步四路对照-001/code')]
import score_text as st  # noqa: E402
from score_large import load_model  # noqa: E402
from tts.mel import MEL_SAMPLE_RATE, MelDecoder, MelDecoderConfig, estimate_mel_lengths, load_vocos  # noqa: E402
import run_four_tracks as rt  # noqa: E402

CAP = 640
PARENT = ROOT / '实验/第二步大数据探索-T28-001/runs/expanded-12000/text-12000.pt'
CACHE = ROOT / '实验/第二步大数据探索-T28-001/prepared/data/expanded.pt'
FINAL = ROOT / '实验/第三步扩量长训-T29-001/runs/final-v1/best.pt'
CASE = 'ac027f5198b56c5f'
TEXT = '但是我梦到食堂人特别多,特别拥挤,那种感觉特别真实,特真实,啊,好明显的焦虑是吗?'
OUT = ROOT / '实验/第二步时长续训-T32-001/prefix-clauses'


def flatten(value):
    while isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    return value


def clauses_of(text):
    parts = re.split(r'[，,。？?；;]', text)
    return [p for p in parts if p.strip()]


@torch.inference_mode()
def render(decoder, voc, features, frames):
    n = torch.tensor([frames])
    mel_lengths = estimate_mel_lengths(n)
    mel = decoder(features[:, :frames, :], n, mel_lengths, int(mel_lengths.max()),
                  first_frame_seconds=st.r.old.CONTRACT['first_frame_seconds'],
                  frame_step_seconds=st.r.old.CONTRACT['frame_step_seconds'])
    return voc.decode(mel.transpose(1, 2).contiguous()).squeeze(0).clamp(-1, 1).cpu().numpy()


def fade(wave, ms=12):
    n = min(len(wave), int(0.001 * ms * MEL_SAMPLE_RATE))
    if n <= 1:
        return wave
    win = np.hanning(2 * n)[:n]
    wave = wave.copy()
    wave[:n] *= win
    wave[-n:] *= win[::-1]
    return wave


def stretch(wave, speed):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'in.wav'
        dst = Path(tmp) / 'out.wav'
        sf.write(src, wave, MEL_SAMPLE_RATE, subtype='PCM_16')
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                        '-i', str(src), '-filter:a', f'atempo={1.0 / speed:.6f}',
                        '-ac', '1', str(dst)], check=True)
        out, _ = sf.read(dst, dtype='float32', always_2d=False)
    return np.asarray(out, dtype=np.float32)


def original_pauses():
    import run_four_tracks as r
    original = None
    for line in (ROOT / '实验/整句续练对照-001/cases.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['segment_id'] == CASE:
            original = Path(row['audio'])
            break
    y, _ = librosa.load(original, sr=MEL_SAMPLE_RATE, mono=True)
    energies, step = r.frame_rms(y, MEL_SAMPLE_RATE)
    db = 20.0 * np.log10(np.maximum(energies, 1e-12))
    threshold = max(float(np.percentile(db, 95)) - r.PAUSE_REL_DB, r.PAUSE_FLOOR_DB)
    voiced = db > threshold
    idx = np.flatnonzero(voiced)
    out = []
    start = None
    for i in range(int(idx[0]), int(idx[-1]) + 1):
        if not voiced[i] and start is None:
            start = i
        elif voiced[i] and start is not None:
            a, b = start * step, i * step
            if b - a >= 0.15:
                out.append(y[int(round(a * MEL_SAMPLE_RATE)):int(round(b * MEL_SAMPLE_RATE))])
            start = None
    return out[:5]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    model, cache, _ = load_model(PARENT, CACHE)
    vocab = cache['vocab']
    state = torch.load(FINAL, map_location='cpu', weights_only=True)
    decoder = MelDecoder(MelDecoderConfig(**state['model_config'])).eval().requires_grad_(False)
    decoder.load_state_dict(state['model'], strict=True)
    voc = load_vocos()
    clauses = clauses_of(TEXT)
    print('clauses', clauses, flush=True)
    segments = []
    for i, clause in enumerate(clauses):
        prefix = ''.join(clauses[:i + 1])
        ids = flatten(st.prepare_text(prefix, 'short', vocab)[0])
        tokens = torch.tensor([ids])
        lengths = torch.tensor([len(ids)])
        _, log_duration, valid = model.encode(tokens, lengths)
        durations = torch.expm1(log_duration.clamp(0, math.log1p(CAP))).round().long().clamp_min(1)
        durations = durations.masked_fill(~valid, 0)
        features, frames, hit, _, _ = model.generate(tokens, lengths, 'direct', cap=CAP)
        if bool(hit):
            raise RuntimeError('frame limit')
        wave = render(decoder, voc, features, int(frames))
        cum = torch.cumsum(durations[0], 0).tolist()
        start = 0 if i == 0 else int(round(cum[sum(len(c) for c in clauses[:i]) - 1] * 480))
        end = int(round(cum[sum(len(c) for c in clauses[:i + 1]) - 1] * 480))
        scale = len(wave) / max(1, int(frames) * 480)
        start, end = int(round(start * scale)), int(round(end * scale))
        start, end = max(0, min(len(wave), start)), max(0, min(len(wave), end))
        segments.append(wave[start:end])
        print(i, clause, 'prefix_chars', len(ids), 'segment_s', round(len(segments[-1]) / MEL_SAMPLE_RATE, 3), flush=True)
    beds = original_pauses()
    print('beds_s', [round(len(x) / MEL_SAMPLE_RATE, 3) for x in beds], flush=True)
    rows = []
    for speed in (1.0, 1.25, 1.3):
        stretched = [stretch(seg, speed) for seg in segments]
        audio = stretched[0]
        for bed, seg in zip(beds, stretched[1:]):
            audio = np.concatenate([audio, fade(bed.astype(np.float32)), seg])
        path = OUT / f'prefix-clauses-speed{speed}.wav'
        sf.write(path, np.clip(audio, -1, 1), MEL_SAMPLE_RATE, subtype='PCM_16')
        m = rt.pause_metrics(path, rt.PAUSE_MIN_S)
        rows.append({'speed': speed, 'seconds': len(audio) / MEL_SAMPLE_RATE,
                     'pause_count': m['pause_count'], 'pause_ratio': m['pause_ratio'],
                     'pauses_s': m['pauses_s']})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    (OUT / 'summary.json').write_text(json.dumps({'clauses': clauses,
                                                  'beds_s': [round(len(x) / MEL_SAMPLE_RATE, 4) for x in beds],
                                                  'results': rows}, ensure_ascii=False, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
