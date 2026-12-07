#!/usr/bin/env python3
"""Compare scored checkpoints and diagnostic acoustic measures against the frozen baseline."""
import argparse
import json
import math
from pathlib import Path


def score_directory(root):
    """Return the directory holding score summaries.

    Remote originals live under ``score/``; delivered local copies live under
    ``scores/``. Prefer the remote layout and fall back to the delivered one.
    """
    remote = root / 'score'
    local = root / 'scores'
    if remote.is_dir():
        return remote
    if local.is_dir():
        return local
    return remote


def read(path):
    return json.loads(Path(path).read_text())


def clean(value):
    """Recursively replace NaN/Inf with None so JSON output stays finite."""
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    score_dir = score_directory(root)
    out = {}
    for name in ('baseline', 'final', 'fusion', 'final-expanded', 'fusion-expanded'):
        valid = score_dir / (name + '-valid')
        test = score_dir / (name + '-test')
        diag = score_dir / (name + '-diagnostic')
        item = {}
        for split, folder in (('valid', valid), ('test', test), ('diagnostic', diag)):
            summary = folder / 'summary.json'
            if summary.exists():
                item[split] = clean(read(summary))
        if item:
            out[name] = item
    if not out:
        raise ValueError(
            f'No score summaries found under {score_dir}; '
            'expected remote score/ or delivered scores/ with *-valid/*-test/*-diagnostic summaries'
        )
    base = out.get('baseline', {}).get('valid', {}).get('frame_weighted_mel_l1')
    for name in out:
        for split in ('valid', 'test'):
            row = out[name].get(split)
            value = row.get('frame_weighted_mel_l1') if row else None
            if row and split == 'valid' and isinstance(base, (int, float)) and base \
                    and isinstance(value, (int, float)):
                row['relative_vs_baseline'] = value / base - 1
    diag = {name: out[name]['diagnostic'] for name in out if 'diagnostic' in out[name]}
    gates = {}
    if 'baseline' in diag:
        b = diag['baseline']
        for name in diag:
            if name == 'baseline':
                continue
            d = diag[name]
            gates[name] = {
                'variation_ratio': d.get('variation_ratio_median'),
                'variation_pass_0.88': d.get('variation_ratio_median', 0) >= 0.88,
                'band_2_4k_delta_db': d.get('band_2_4k_delta_db_median'),
                'band_pass_minus_0.4db': d.get('band_2_4k_delta_db_median', -9) >= -0.4,
                'mel_l1': d.get('frame_weighted_mel_l1'),
                'mel_not_worse': d.get('frame_weighted_mel_l1', 9) <= b.get('frame_weighted_mel_l1', 0),
            }
    full = {}
    for name in ('baseline', 'fusion'):
        path = score_dir / ('full-' + name + '-test')
        if (path / 'summary.json').exists():
            full[name] = clean(read(path / 'summary.json'))
    full_gates = {}
    if 'baseline' in full and 'fusion' in full:
        b, f = full['baseline'], full['fusion']
        full_gates['fusion'] = {
            'variation_ratio': f['variation_ratio_median'],
            'variation_pass_0.88': f['variation_ratio_median'] >= 0.88,
            'band_2_4k_delta_db': f['band_2_4k_delta_db_median'],
            'band_pass_minus_0.4db': f['band_2_4k_delta_db_median'] >= -0.4,
            'mel_l1': f['frame_weighted_mel_l1'],
            'mel_not_worse': f['frame_weighted_mel_l1'] <= b['frame_weighted_mel_l1'],
            'pause_delta_db': f['pause_delta_db_median'],
            'pause_not_worse': f['pause_delta_db_median'] <= b['pause_delta_db_median'],
        }
    result = {'scores': out, 'diagnostic_gates': gates, 'full_test': full, 'full_test_gates': full_gates}
    per_segment = root / '逐段统计.json'
    if per_segment.exists():
        result['per_segment'] = clean(read(per_segment))
    destination = root / 'comparison.json'
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
