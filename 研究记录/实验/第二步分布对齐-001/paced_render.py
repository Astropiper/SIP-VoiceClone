#!/usr/bin/env python3
"""Zero-training pacing test: split at punctuation, scale durations, insert gaps."""
from __future__ import annotations

import json
import math
import re
import sys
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
CASE = 'ac027f5198b56c5f'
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


def split_clauses(text):
    parts = re.split(r'([，,。？?；;])', text)
    out = []
    for i in range(0, len(parts) - 1, 2):
        clause = parts[i] + parts[i + 1]
        if clause.strip():
            out.append(clause)
    if parts[-1].strip():
        out.append(parts[-1])
    return out


def main() -> int:
    out = ROOT / '实验/第二步时长续训-T32-001/paced-test'
    out.mkdir(parents=True, exist_ok=True)
    model, cache, _ = load_model(PARENT, CACHE)
    vocab = cache['vocab']
    state = torch.load(FINAL, map_location='cpu', weights_only=True)
    decoder = MelDecoder(MelDecoderConfig(**state['model_config'])).eval().requires_grad_(False)
    decoder.load_state_dict(state['model'], strict=True)
    voc = load_vocos()
    clauses = split_clauses(TEXT)
    results = []
    for speed in (1.0, 1.2, 1.3):
        for gap in (0.30, 0.45):
            pieces = []
            for clause in clauses:
                ids = flatten(st.prepare_text(clause, 'short', vocab)[0])
                tokens = torch.tensor([ids])
                lengths = torch.tensor([len(ids)])
                _, log_duration, valid = model.encode(tokens, lengths)
                durations = torch.expm1(log_duration.clamp(0, math.log1p(CAP))).round().long().clamp_min(1)
                durations = durations.masked_fill(~valid, 0)
                scaled = (durations.float() * speed).round().long().clamp_min(1)
                scaled = scaled.masked_fill(~valid, 0)
                features, frames, hit, _, _ = model.generate(tokens, lengths, 'direct', cap=CAP, durations=scaled)
                if bool(hit):
                    raise RuntimeError('frame limit')
                wave = render(decoder, voc, features, int(frames))
                pieces.append(wave)
                pause = 0.55 if clause[-1] in '。？?；;' else gap
                pieces.append(np.zeros(round(MEL_SAMPLE_RATE * pause), dtype=np.float32))
            audio = np.concatenate(pieces[:-1])
            path = out / f'long-speed{speed}-gap{gap}.wav'
            sf.write(path, np.clip(audio, -1, 1), MEL_SAMPLE_RATE, subtype='PCM_16')
            pause = rt.pause_metrics(path, rt.PAUSE_MIN_S)
            results.append({'speed': speed, 'gap': gap, 'seconds': len(audio) / MEL_SAMPLE_RATE,
                            'pause_count': pause['pause_count'], 'pause_ratio': pause['pause_ratio'],
                            'speech_span_s': pause['speech_span_s']})
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    (out / 'summary.json').write_text(json.dumps({'text': TEXT, 'clauses': clauses, 'results': results},
                                                 ensure_ascii=False, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
