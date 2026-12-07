#!/usr/bin/env python3
"""Create a rare-row upweighted copy of the stage-2 cache."""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import torch

SRC = Path('/data/wsl/语音信息合成/实验/第二步大数据探索-T28-001/prepared/data/expanded.pt')
OUT = Path('/data/wsl/语音信息合成/实验/第二步大数据探索-T28-001/prepared/data/rare-upweight.pt')


def main() -> int:
    cache = torch.load(SRC, map_location='cpu', weights_only=True)
    weighted = []
    counts = Counter()
    for row in cache['rows']:
        text = row.get('text', '')
        weight = 1
        if '拥' in text or '挤' in text:
            weight = max(weight, 60)
            counts['拥/挤'] += 1
        if '真实' in text:
            weight = max(weight, 25)
            counts['真实'] += 1
        if '特真实' in text or '特别真实' in text:
            weight = max(weight, 100)
            counts['特真实/特别真实'] += 1
        if '特' in text:
            weight = max(weight, 4)
            counts['特'] += 1
        weighted.extend([row] * weight)
    base = {key: value for key, value in cache.items() if key != 'rows'}
    base['rows'] = weighted
    base['weighting'] = {'rare_upweight': True, 'counts': dict(counts),
                         'source_rows': len(cache['rows']), 'weighted_rows': len(weighted)}
    torch.save(base, OUT)
    print('rows', len(cache['rows']), '->', len(weighted), 'counts', dict(counts))
    print('sha256', hashlib.sha256(OUT.read_bytes()).hexdigest())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
