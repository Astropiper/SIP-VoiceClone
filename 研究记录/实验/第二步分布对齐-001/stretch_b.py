#!/usr/bin/env python3
"""B (best word pronunciation) + waveform time-stretch + comma pauses."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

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
TEXT = '但是我梦到食堂人特别多,特别拥挤,那种感觉特别真实,特真实,啊,好明显的焦虑是吗?'


def flatten(value):
    while isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    return value


@torch.inference_mode()
def render(decoder, voc, features, frames):
    n = torch.tensor([frames])
    mel_lengths = estimate_mel_lengths(n)
    mel = decoder(features[:, :frames, :], n, mel_lengths, int(mel_lengths.max()),
                  first_frame_seconds=st.r.old.CONTRACT['first_frame_seconds'],
                  frame_step_seconds=st.r.old.CONTRACT['frame_step_seconds'])
    return voc.decode(mel.transpose(1, 2).contiguous()).squeeze(0).clamp(-1, 1).cpu().numpy()


def comma_cuts(text):
    cuts = []
    for i, ch in enumerate(text):
        if ch in ',，':
            cuts.append(len(st.norm(text[:i])))
    return [c for c in cuts if c > 0]


def insert_at(audio, positions, gap):
    out = audio.copy()
    for at in reversed(sorted(positions)):
        at = min(len(out), max(0, int(round(at))))
        out = np.concatenate([out[:at], np.zeros(round(MEL_SAMPLE_RATE * gap), dtype=np.float32), out[at:]])
    return out


def main() -> int:
    out = ROOT / '实验/第二步时长续训-T32-001/stretch-b'
    out.mkdir(parents=True, exist_ok=True)
    model, cache, _ = load_model(PARENT, CACHE)
    vocab = cache['vocab']
    state = torch.load(FINAL, map_location='cpu', weights_only=True)
    decoder = MelDecoder(MelDecoderConfig(**state['model_config'])).eval().requires_grad_(False)
    decoder.load_state_dict(state['model'], strict=True)
    voc = load_vocos()
    ids = flatten(st.prepare_text(TEXT, 'short', vocab)[0])
    tokens = torch.tensor([ids])
    lengths = torch.tensor([len(ids)])
    _, log_duration, valid = model.encode(tokens, lengths)
    durations = torch.expm1(log_duration.clamp(0, math.log1p(CAP))).round().long().clamp_min(1)
    durations = durations.masked_fill(~valid, 0)
    features, frames, hit, _, _ = model.generate(tokens, lengths, 'direct', cap=CAP)
    if bool(hit):
        raise RuntimeError('frame limit')
    wave = render(decoder, voc, features, int(frames))
    sf.write(out / 'b-nopause.wav', wave, MEL_SAMPLE_RATE, subtype='PCM_16')
    cuts = comma_cuts(TEXT)
    cum = torch.cumsum(durations[0], 0).tolist()
    cut_samples = [int(round(cum[c - 1] * 480)) for c in cuts]
    rows = []
    for speed, gap in ((1.25, 0.65), (1.3, 0.52), (1.3, 0.45), (1.35, 0.45)):
        with tempfile.TemporaryDirectory() as tmp:
            stretched_path = Path(tmp) / 'stretched.wav'
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y',
                            '-i', str(out / 'b-nopause.wav'),
                            '-filter:a', f'atempo={1.0 / speed:.6f}',
                            '-ac', '1', str(stretched_path)], check=True)
            stretched, _ = sf.read(stretched_path, dtype='float32', always_2d=False)
        stretched = np.asarray(stretched, dtype=np.float32)
        scale = len(stretched) / len(wave)
        audio = insert_at(stretched, [p * scale for p in cut_samples], gap)
        path = out / f'stretch-b-speed{speed}-gap{gap}.wav'
        sf.write(path, np.clip(audio, -1, 1), MEL_SAMPLE_RATE, subtype='PCM_16')
        m = rt.pause_metrics(path, rt.PAUSE_MIN_S)
        rows.append({'speed': speed, 'gap': gap, 'seconds': len(audio) / MEL_SAMPLE_RATE,
                     'pause_count': m['pause_count'], 'pause_ratio': m['pause_ratio'],
                     'speech_span_s': m['speech_span_s'], 'pauses_s': m['pauses_s']})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    (out / 'summary.json').write_text(json.dumps({'text': TEXT, 'cuts': cuts,
                                                  'cut_samples': cut_samples,
                                                  'b_seconds': len(wave) / MEL_SAMPLE_RATE,
                                                  'results': rows}, ensure_ascii=False, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
