#!/usr/bin/env python3
"""Render a few fixed development cases through the T29 `final` decoder.

This is for human listening only.  It uses the same model loader, text front
end and renderer as score_large.py, but writes per-model audio and a manifest
instead of running ASR.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path('/data/wsl/语音信息合成')
T28 = ROOT / '实验/第二步大数据探索-T28-001'
FINAL = ROOT / '实验/第三步扩量长训-T29-001/runs/final-v1/best.pt'
sys.path.insert(0, str(T28 / 'code'))

import score_large as S  # noqa: E402
from tts.mel import MelDecoder, MelDecoderConfig, load_vocos  # noqa: E402

SELECTED = [
    ('dev-short-06', '短句：C7 6 处 → 扩量12k 0 处；旧 D 仍有 3 处'),
    ('dev-short-12', '短句：C7 6 处 → 扩量12k 0 处；旧 D 仍有 2 处'),
    ('0002', '原九段难句：食堂人特别多/特别拥挤/特真实/啊；C7 6 处，扩量12k 1 处'),
    ('dev-long-01', '73 字长段：C7 23 处，旧 D 17 处，扩量12k 0 处'),
    ('dev-swap-04-A', '换词：目标“词典”而不是“小说”；C7 8 处，旧 D 5 处，扩量12k 0 处'),
    ('dev-long-04', '反例：扩量6k 3 处，扩量12k 5 处；避免只挑赢的句'),
]

MODELS = [
    ('c7', 'C7 父档 4k', ROOT / '实验/第二步细节续练-001/c7-bd/run/text-04000.pt',
     ROOT / '实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt'),
    ('d', '旧② D 6k', ROOT / '实验/新二续练-T23-001/coverage-expanded/text-06000.pt',
     ROOT / '实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt'),
    ('exp6', '扩量 6k', T28 / 'runs/expanded-06000/text-06000.pt', T28 / 'prepared/data/expanded.pt'),
    ('exp12', '扩量 12k', T28 / 'runs/expanded-12000/text-12000.pt', T28 / 'prepared/data/expanded.pt'),
]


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
    return decoder, load_vocos(), state


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '6')))
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f'output already exists: {out}')
    out.mkdir(parents=True)
    audio = out / 'audio'
    audio.mkdir()

    cases, bank_sha = S.base.load_questions(S.QUESTIONS, 'development', S.LOCK)
    cases = cases + S.original_cases()
    by_id = {case['id']: case for case in cases}
    missing = [case_id for case_id, _ in SELECTED if case_id not in by_id]
    if missing:
        raise SystemExit(f'missing selected cases: {missing}')

    dev9 = [json.loads(line) for line in S.DEV9.read_text().splitlines() if line.strip()]
    original = {f'000{index}': row['audio'] for index, row in enumerate(dev9, 1)}

    decoder, voc, decoder_state = load_final()
    for name, label, checkpoint, cache in MODELS:
        model, cache_data, ident = S.load_model(checkpoint, cache)
        model_dir = audio / name
        model_dir.mkdir()
        for case_id, _ in SELECTED:
            meta = S.base.render_case(by_id[case_id], model, cache_data['vocab'], decoder, voc, model_dir)
            print(json.dumps({'model': name, 'case': case_id, 'audio': meta.get('audio'),
                              'rejected': meta.get('rejected')}, ensure_ascii=False), flush=True)
        del model, cache_data

    original_dir = audio / 'original'
    original_dir.mkdir()
    original_files = {}
    for case_id, _ in SELECTED:
        if case_id in original:
            wave = S.c.read_mono(Path(original[case_id]), 24000)
            path = original_dir / f'{case_id}.wav'
            sf.write(path, wave, 24000, subtype='PCM_16')
            original_files[case_id] = f'original/{case_id}.wav'

    manifest = {
        'status': 'completed',
        'bank_sha256': bank_sha,
        'decoder': {
            'path': str(FINAL),
            'sha256': sha256_file(FINAL),
            'update': decoder_state.get('update'),
            'model_config': decoder_state['model_config'],
        },
        'scope': 'human listening selection; development cases only; no ASR',
        'cases': [
            {
                'id': case_id,
                'kind': by_id[case_id].get('kind'),
                'text': by_id[case_id].get('text'),
                'chars': len(by_id[case_id].get('text') or ''),
                'duration_s': by_id[case_id].get('duration_s'),
                'note': note,
            }
            for case_id, note in SELECTED
        ],
        'tracks': [{'name': name, 'label': label} for name, label, _, _ in MODELS],
        'original': original_files,
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'out': str(out), 'cases': len(SELECTED), 'tracks': len(MODELS)}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
