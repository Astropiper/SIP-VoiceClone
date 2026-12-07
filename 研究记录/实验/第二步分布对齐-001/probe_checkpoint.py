#!/usr/bin/env python3
"""Render the long case and isolated probe words for an arbitrary checkpoint."""
from __future__ import annotations

import argparse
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
FINAL = ROOT / '实验/第三步扩量长训-T29-001/runs/final-v1/best.pt'
LONG = '但是我梦到食堂人特别多,特别拥挤,那种感觉特别真实,特真实,啊,好明显的焦虑是吗?'
WORDS = ['拥挤', '真实', '特别真实', '特真实', '特别多', '人特别多']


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
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model, cache, receipt = load_model(args.checkpoint, args.data)
    vocab = cache['vocab']
    state = torch.load(FINAL, map_location='cpu', weights_only=True)
    decoder = MelDecoder(MelDecoderConfig(**state['model_config'])).eval().requires_grad_(False)
    decoder.load_state_dict(state['model'], strict=True)
    voc = load_vocos()
    rows = []
    for name, text in [('long', LONG)] + [(w, w) for w in WORDS]:
        ids = flatten(st.prepare_text(text, 'short', vocab)[0])
        tokens = torch.tensor([ids])
        lengths = torch.tensor([len(ids)])
        features, frames, hit, _, _ = model.generate(tokens, lengths, 'direct', cap=CAP)
        if bool(hit):
            raise RuntimeError(f'frame limit: {name}')
        wave = render(decoder, voc, features, int(frames))
        path = args.out / f'{name}.wav'
        sf.write(path, wave, MEL_SAMPLE_RATE, subtype='PCM_16')
        rows.append({'name': name, 'text': text, 'seconds': round(len(wave) / MEL_SAMPLE_RATE, 3),
                     'tokens': [vocab[i] for i in ids], 'checkpoint': str(args.checkpoint), 'receipt': receipt})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    (args.out / 'render.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
