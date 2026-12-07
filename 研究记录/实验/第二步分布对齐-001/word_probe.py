#!/usr/bin/env python3
"""Render isolated words to probe pronunciation coverage."""
from __future__ import annotations

import json
import math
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
                str(ROOT / '程序/SIP-VoiceClone')]
import score_text as st  # noqa: E402
from score_large import load_model  # noqa: E402
from tts.mel import MEL_SAMPLE_RATE, MelDecoder, MelDecoderConfig, estimate_mel_lengths, load_vocos  # noqa: E402

CAP = 640
PARENT = ROOT / '实验/第二步大数据探索-T28-001/runs/expanded-12000/text-12000.pt'
CACHE = ROOT / '实验/第二步大数据探索-T28-001/prepared/data/expanded.pt'
FINAL = ROOT / '实验/第三步扩量长训-T29-001/runs/final-v1/best.pt'
WORDS = ['拥挤', '真实', '特别真实', '特真实', '特别多', '人特别多', '真实感', '拥挤感']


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


def main() -> int:
    out = ROOT / '实验/第二步时长续训-T32-001/word-probe'
    out.mkdir(parents=True, exist_ok=True)
    model, cache, _ = load_model(PARENT, CACHE)
    vocab = cache['vocab']
    state = torch.load(FINAL, map_location='cpu', weights_only=True)
    decoder = MelDecoder(MelDecoderConfig(**state['model_config'])).eval().requires_grad_(False)
    decoder.load_state_dict(state['model'], strict=True)
    voc = load_vocos()
    rows = []
    for word in WORDS:
        ids = flatten(st.prepare_text(word, 'short', vocab)[0])
        tokens = torch.tensor([ids])
        lengths = torch.tensor([len(ids)])
        features, frames, hit, _, _ = model.generate(tokens, lengths, 'direct', cap=CAP)
        if bool(hit):
            raise RuntimeError(f'frame limit: {word}')
        wave = render(decoder, voc, features, int(frames))
        path = out / f'{word}.wav'
        sf.write(path, wave, MEL_SAMPLE_RATE, subtype='PCM_16')
        rows.append({'word': word, 'tokens': [vocab[i] for i in ids], 'seconds': round(len(wave) / MEL_SAMPLE_RATE, 3),
                     'path': str(path)})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    (out / 'summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
