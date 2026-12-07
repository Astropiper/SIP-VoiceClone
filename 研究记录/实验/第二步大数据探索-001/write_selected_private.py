#!/usr/bin/env python3
"""Write the private selection manifest for the expanded stage-2 cache.

Every row (old 1,448 plus new expanded rows) is emitted with its source path,
source digest, PCM digest and segment id, in the same order as
``data/expanded.pt``.  This file contains private audio paths and transcripts,
so it stays on the server; only counts and digests are reported elsewhere.

It refuses to write if the emitted order does not match ``expanded.pt`` or if
any provenance field disagrees with the frozen manifest / full pool.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from pathlib import Path

import torch

ROOT = Path('/data/wsl/语音信息合成')
DATA = ROOT / '实验/第二步大数据探索-T28-001/prepared/data'
ALIGNED = ROOT / '实验/第二步大数据探索-T28-001/prepared/aligned.pt'
MANIFEST = ROOT / '实验/字音扩量-task21-ncZLmW/training-private.jsonl'
FULL = ROOT / '实验/还原训练数据-机筛-002/full-train.jsonl'
EXPANDED = DATA / 'expanded.pt'
OUT = DATA / 'selected-private.jsonl'


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def characters(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKC', text) if unicodedata.category(c)[0] in 'LN')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    os.umask(0o077)

    aligned = torch.load(ALIGNED, weights_only=True, map_location='cpu')
    old_rows = aligned['old_rows']
    new_rows = aligned['new_rows']
    manifest = load_jsonl(MANIFEST)
    full = load_jsonl(FULL)
    full_by_seg = {row['segment_id']: row for row in full}

    lines: list[dict] = []
    for row in old_rows:
        idx = int(row['id'])
        src = manifest[idx]
        assert src['source'] == row['source'], f'old source mismatch {idx}'
        assert characters(src['text']) == row['text'], f'old text mismatch {idx}'
        assert aligned['old_source_hashes'][row['id']] == src['sha256']
        fr = full_by_seg[src['segment_id']]
        lines.append({
            'id': row['id'], 'source': src['source'], 'audio': src['audio'],
            'segment_id': src['segment_id'], 'sha256': src['sha256'],
            'pcm_sha256': fr['pcm_sha256'], 'duration_s': fr['duration_s'],
            'text': row['text'],
        })

    for nr in new_rows:
        seg = nr['id'][5:]
        fr = full_by_seg[seg]
        assert fr['source'] == nr['source'], f'new source mismatch {seg}'
        assert characters(fr['text']) == nr['text'], f'new text mismatch {seg}'
        assert fr['sha256'] == nr['source_sha256'], f'new sha mismatch {seg}'
        assert fr['audio'] == nr['audio'], f'new audio mismatch {seg}'
        lines.append({
            'id': nr['id'], 'source': nr['source'], 'audio': nr['audio'],
            'segment_id': seg, 'sha256': nr['source_sha256'],
            'pcm_sha256': fr['pcm_sha256'], 'duration_s': fr['duration_s'],
            'text': nr['text'],
        })

    # Because manifest and full pools are one-file-per-segment, the audio path,
    # PCM digest, source digest, segment id and text must all be globally unique.
    for key in ('audio', 'pcm_sha256', 'sha256', 'segment_id', 'text'):
        values = [line[key] for line in lines]
        assert len(set(values)) == len(values), f'duplicate {key} in selection'

    # Order must match expanded.pt when it exists.
    if EXPANDED.exists():
        expanded = torch.load(EXPANDED, weights_only=True, map_location='cpu')
        assert len(expanded['rows']) == len(lines), 'expanded row count mismatch'
        for i, (row, line) in enumerate(zip(expanded['rows'], lines)):
            assert row['id'] == line['id'], f'order id mismatch at {i}'
            assert row['source'] == line['source'], f'order source mismatch at {i}'
            assert expanded['source_hashes'][row['id']] == line['sha256'], f'order sha mismatch at {i}'

    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with args.out.open('w') as stream:
        for line in lines:
            stream.write(json.dumps(line, ensure_ascii=False) + '\n')
    os.chmod(args.out, 0o600)

    print(json.dumps({
        'selected_private': str(args.out),
        'old_rows': len(old_rows),
        'new_rows': len(new_rows),
        'total': len(lines),
        'sessions': len({line['source'] for line in lines}),
    }, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())