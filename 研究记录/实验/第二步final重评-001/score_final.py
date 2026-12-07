#!/usr/bin/env python3
"""Run the pinned stage-2 development scorer with the T29 `final` stage-3 decoder.

Only the decoder is different from score_large.py; the question bank, ASR,
speaker model, aggregation and evaluator hash are unchanged.  The wrapper
patches run_text.load_voc_and_decoder before calling score_large.main().
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path('/data/wsl/语音信息合成')
T28 = ROOT / '实验/第二步大数据探索-T28-001'
FINAL = ROOT / '实验/第三步扩量长训-T29-001/runs/final-v1/best.pt'
sys.path.insert(0, str(T28 / 'code'))

import score_large as S  # noqa: E402
from tts.mel import MelDecoder, MelDecoderConfig, load_vocos  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_final():
    state = torch.load(FINAL, map_location='cpu', weights_only=True)
    decoder = MelDecoder(MelDecoderConfig(**state['model_config'])).eval().requires_grad_(False)
    decoder.load_state_dict(state['model'], strict=True)
    return decoder, load_vocos()


def main() -> int:
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '6')))
    S.r.load_voc_and_decoder = load_final
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    code = S.main()
    state = torch.load(FINAL, map_location='cpu', weights_only=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'decoder.json').write_text(json.dumps({
        'path': str(FINAL),
        'sha256': sha256_file(FINAL),
        'update': state.get('update'),
        'model_config': state['model_config'],
        'loader': str(Path(__file__).resolve()),
        'scope': 'same scorer and question bank; only stage-3 decoder changed',
    }, ensure_ascii=False, indent=2) + '\n')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
