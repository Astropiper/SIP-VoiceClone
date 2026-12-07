#!/usr/bin/env python3
"""Step 0: render the 11.19 s case with punctuation splitting and fixed gaps."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path('/data/wsl/语音信息合成')
sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'
sys.path[:0] = [str(ROOT / '实验/第二步大数据探索-T28-001/code'),
                str(ROOT / '实验/新二续练-T23-001'),
                str(ROOT / '实验/第二步开发试跑-YxdwIB'),
                str(ROOT / '实验/整句续练对照-001'),
                str(ROOT / '程序/SIP-VoiceClone'),
                str(ROOT / '实验/第二步四路对照-001/code')]

import torch
from tts.mel import MelDecoder, MelDecoderConfig, load_vocos
import score_text as st
from score_large import load_model
import run_four_tracks as rt

CASE = 'ac027f5198b56c5f'


def main() -> int:
    out = Path('/data/wsl/语音信息合成/实验/第二步时长续训-T32-001/step0-split')
    out.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / '实验/第二步大数据探索-T28-001/runs/expanded-12000/text-12000.pt'
    data = ROOT / '实验/第二步大数据探索-T28-001/prepared/data/expanded.pt'
    final = ROOT / '实验/第三步扩量长训-T29-001/runs/final-v1/best.pt'
    model, cache, ident = load_model(ckpt, data)
    vocab = cache['vocab']
    state = torch.load(final, map_location='cpu', weights_only=True)
    decoder = MelDecoder(MelDecoderConfig(**state['model_config'])).eval().requires_grad_(False)
    decoder.load_state_dict(state['model'], strict=True)
    voc = load_vocos()
    st.r.load_voc_and_decoder = lambda: (decoder, voc)
    text = None
    for line in (ROOT / '实验/整句续练对照-001/cases.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['segment_id'] == CASE:
            text = row['text']
            break
    if text is None:
        raise SystemExit('case not found')
    case = {'id': 'long-split', 'kind': 'long', 'text': text}
    folder = out / 'audio'
    folder.mkdir(exist_ok=True)
    result = st.render_case(case, model, vocab, decoder, voc, folder)
    pause = rt.pause_metrics(folder / 'long-split.wav', rt.PAUSE_MIN_S)
    print(json.dumps({'case': CASE, 'text': text, 'render': result, 'pause': pause},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
