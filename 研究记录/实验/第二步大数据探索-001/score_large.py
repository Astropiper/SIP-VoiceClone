#!/usr/bin/env python3
"""Fixed development scoring for stage-2 direct models.

Reuses the pinned T23 development question loader, renderer, and CPU ASR
rules.  Adds the original nine development utterances and four original
swap pairs.  No sealed questions are read.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path('/data/wsl/语音信息合成')
RUN = ROOT / '实验/新二续练-T23-001'
ASSET = ROOT / '实验/按字生成-T22-001'
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'
sys.path[:0] = [str(HERE), str(ASSET), str(ROOT / '实验/第二步开发试跑-YxdwIB'),
                str(ROOT / '程序/SIP-VoiceClone'), str(ROOT / '实验/第二步四路对照-001/code')]
spec = importlib.util.spec_from_file_location('t23score', RUN / 'score_text.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from score_compare import c, r  # noqa: E402
import torch  # noqa: E402

QUESTIONS = RUN / '锁定题-v3/development-questions.json'
LOCK = RUN / '锁定题-v3/LOCK-RECEIPT.json'
DEV9 = ROOT / '实验/整句续练对照-001/cases.jsonl'
ORIGINAL_SWAP = ROOT / '实验/旧二换词-SeQPdc/protocol.json'


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_model(checkpoint: Path, cache_path: Path):
    receipt = json.loads(checkpoint.with_suffix('.json').read_bytes())
    digest = sha256_file(checkpoint)
    if digest != receipt['sha256']:
        raise ValueError('checkpoint digest mismatch')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cache = torch.load(cache_path, map_location='cpu', weights_only=True)
    if sha256_file(cache_path) != receipt.get('cache_sha256', state.get('cache_sha256')):
        if state.get('cache_sha256') != sha256_file(cache_path):
            raise ValueError('checkpoint/cache mismatch')
    if state['vocab'] != cache['vocab'] or state['contract'] != cache['contract']:
        raise ValueError('checkpoint/cache contract mismatch')
    if not torch.equal(state['model']['center'], cache['center']) or not torch.equal(state['model']['scale'], cache['scale']):
        raise ValueError('normalization mismatch')
    config = state['config']
    if 'field_width' in config:
        from condition_model_fullrank import Config, Model
    elif 'delta_weight' in config:
        from condition_model_detail import Config, Model
    else:
        from condition_model import Config, Model
    model = Model(Config(**config), cache['center'], cache['scale']).eval()
    model.load_state_dict(state['model'], strict=True)
    return model, cache, {'checkpoint_sha256': digest, 'cache_sha256': sha256_file(cache_path),
                          'step': state['step'], 'config': config}


def original_cases():
    cases = []
    for index, row in enumerate([json.loads(line) for line in DEV9.read_text().splitlines() if line.strip()], 1):
        cases.append({'id': f'000{index}', 'kind': 'dev9', 'text': row['text'], 'source': row['source']})
    pairs = json.loads(ORIGINAL_SWAP.read_text())['pairs']
    for pair in pairs:
        for tag, prompt, words in zip('AB', pair['prompts'], (pair['words'], pair['words'][::-1]), strict=True):
            cases.append({'id': f'orig-swap-{pair["id"]}-{tag}', 'pair': pair['id'], 'kind': 'original_swap',
                          'text': prompt, 'words': words})
    return cases


def flatten(rows, kind):
    selected = [row for row in rows if row['kind'] == kind]
    return {'n': len(selected), 'edits': sum(row['score']['edit_distance'] for row in selected),
            'chars': sum(row['chars'] for row in selected),
            'rejected': sum('rejected' in row for row in selected)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--skip-speaker', action='store_true')
    args = parser.parse_args()
    if args.device != 'cpu':
        parser.error('fixed scoring runs on CPU')
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    audio = args.out / 'audio'; audio.mkdir()
    score_folder = args.out / 'score-input'; score_folder.mkdir()
    started = time.monotonic()
    model, cache, ident = load_model(args.checkpoint, args.data)
    active = {int(i) for row in cache['rows'] for i in row['tokens'].tolist()}
    vocab = [token if index < 2 or index in active else f'<inactive:{index}>'
             for index, token in enumerate(cache['vocab'])]
    cases, bank_sha = base.load_questions(QUESTIONS, 'development', LOCK)
    cases = cases + original_cases()
    decoder, voc = r.load_voc_and_decoder()
    rows = [dict(case, **base.render_case(case, model, vocab, decoder, voc, audio)) for case in cases]
    del decoder, voc
    asr = c.VerifiedASR(repo=c.find_repo(ROOT, None), model_dir=ROOT / '模型/ASR-project-verified-001',
                        device='cpu', dtype='float32', batch_size=2, max_new_tokens=256, language='Chinese')
    asr.load()
    names = [name for row in rows if 'audio' in row for name in [row['audio'], *row['segments']]]
    transcripts = base.transcribe(asr, audio, score_folder, names)
    for row in rows:
        base.score_row(row, transcripts)
        if row['kind'] == 'original_swap':
            wanted, other = map(base.norm, row['words'])
            recognized = base.norm(transcripts.get(row.get('audio'), ''))
            row['target_only'] = wanted in recognized and other not in recognized
    r.tp.atomic_json(args.out / 'transcripts-private.json', transcripts)
    r.tp.atomic_json(args.out / 'scores-private.json', {'rows': rows})
    t23 = base.aggregate([row for row in rows if row['kind'] in ('short', 'swap', 'long')])
    speaker_median = None
    pause_summary = None
    if not args.skip_speaker:
        import run_four_tracks as rt
        speaker = rt.Speaker()
        with tempfile.TemporaryDirectory(prefix='t28-speaker-', dir='/tmp') as folder:
            values = [speaker.cosine(audio / row['audio'], Path(folder)) for row in rows
                      if row['kind'] == 'dev9' and 'audio' in row]
        speaker_median = float(statistics.median(values))
        pause_rows = [rt.pause_metrics(audio / row['audio'], rt.PAUSE_MIN_S) for row in rows
                      if row['kind'] in ('dev9', 'short') and 'audio' in row]
        pause_summary = {'n': len(pause_rows),
                         'pause_count_median': float(statistics.median(row['pause_count'] for row in pause_rows)),
                         'pause_ratio_median': float(statistics.median(row['pause_ratio'] for row in pause_rows)),
                         'longest_pause_s_median': float(statistics.median(row['longest_pause_s'] for row in pause_rows))}
    original = [row for row in rows if row['kind'] == 'original_swap']
    original_pairs = {}
    for row in original:
        original_pairs[row['pair']] = original_pairs.get(row['pair'], True) and bool(row['target_only'])
    aggregates = {
        'short': t23['short'], 'swap': t23['swap'], 'long': t23['long'],
        'swap_pairs': t23['swap_pairs'], 'long_flags': t23['long_flags'],
        'dev9': flatten(rows, 'dev9'), 'original_swap': flatten(rows, 'original_swap'),
        'original_swap_pairs': original_pairs,
    }
    result = {**ident, 'data_sha256': sha256_file(args.data), 'status': 'completed',
              'split': 'development', 'question_sha256': bank_sha,
              'evaluator_sha256': sha256_file(Path(__file__)), 'seconds': time.monotonic() - started,
              'speaker_cosine_median': speaker_median, 'pause_metrics': pause_summary,
              'aggregates': aggregates,
              'scope': 'text only development; sealed questions not read; machine flags are not human listening'}
    r.tp.atomic_json(args.out / 'summary.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'long_flags'}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
