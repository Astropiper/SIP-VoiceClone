#!/usr/bin/env python3
"""Select only from completed, same-question development evaluations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def read_summary(path: Path) -> dict:
    value = json.loads(path.read_text())
    if value.get('status') not in ('completed', 'complete'):
        raise ValueError(f'Incomplete evaluation: {path}')
    for key in ('checkpoint_sha256', 'data_sha256', 'evaluator_sha256', 'question_sha256'):
        if not value.get(key):
            raise ValueError(f'Missing evaluation identity {key}: {path}')
    return value


def edits(summary: dict, kind: str) -> int:
    return int(summary['aggregates'][kind]['edits'])


def pairs(summary: dict, key: str) -> int:
    values = summary['aggregates'][key].values()
    if not all(type(value) is bool for value in values):
        raise ValueError('Swap results must be boolean')
    return sum(values)


def long_bad(summary: dict) -> set[tuple]:
    result = set()
    for case, flags in summary['aggregates']['long_flags'].items():
        for key in ('missing', 'repeat'):
            result.update((case, key, item) for item in flags[key])
        for key in ('tail', 'rejected'):
            if flags.get(key):
                result.add((case, key))
    return result


def compare(baseline: dict, control: dict, expanded: dict) -> dict:
    for key in ('evaluator_sha256', 'question_sha256'):
        if not (baseline[key] == control[key] == expanded[key]):
            raise ValueError(f'Not comparable: {key}')
    for kind in ('short', 'long', 'dev9'):
        if len({row['aggregates'][kind]['chars'] for row in (baseline, control, expanded)}) != 1:
            raise ValueError(f'Changed scoring denominator: {kind}')
    control_edits = edits(control, 'short')
    expanded_edits = edits(expanded, 'short')
    relative = (control_edits - expanded_edits) / control_edits if control_edits else 0.0
    gates = {
        'short_relative_improvement': relative >= .15,
        'short_better_than_parent': expanded_edits < edits(baseline, 'short'),
        'dev9_not_worse': edits(expanded, 'dev9') <= edits(baseline, 'dev9') + 3,
        'swaps_not_worse': pairs(expanded, 'swap_pairs') >= pairs(baseline, 'swap_pairs'),
        'original_swaps_not_worse': pairs(expanded, 'original_swap_pairs') >= pairs(baseline, 'original_swap_pairs'),
        'long_no_new_flags': not (long_bad(expanded) - long_bad(baseline)),
        'long_no_more_rejections': expanded['aggregates']['long']['rejected'] <= baseline['aggregates']['long']['rejected'],
    }
    speaker_baseline = baseline.get('speaker_cosine_median')
    speaker_candidate = expanded.get('speaker_cosine_median')
    speaker_complete = speaker_baseline is not None and speaker_candidate is not None
    gates['speaker_not_worse'] = bool(speaker_complete and math.isfinite(speaker_baseline)
        and math.isfinite(speaker_candidate) and speaker_candidate >= speaker_baseline - .02)
    return {
        'gates': gates, 'qualified': all(gates.values()), 'speaker_complete': speaker_complete,
        'short_relative_improvement': relative, 'short_edits': expanded_edits,
        'dev9_edits': edits(expanded, 'dev9'), 'swap_pairs': pairs(expanded, 'swap_pairs'),
        'original_swap_pairs': pairs(expanded, 'original_swap_pairs'),
        'checkpoint_sha256': expanded['checkpoint_sha256'],
        'data_sha256': expanded['data_sha256'],
        'main_gain': gates['short_relative_improvement'] and gates['short_better_than_parent'],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--node', action='append', nargs=3, metavar=('STEP', 'CONTROL', 'EXPANDED'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    baseline = read_summary(args.baseline)
    nodes = []
    previous_step = 0
    for raw_step, control_path, expanded_path in args.node:
        step = int(raw_step)
        if step <= previous_step:
            raise ValueError('Observation steps must increase')
        previous_step = step
        result = compare(baseline, read_summary(Path(control_path)), read_summary(Path(expanded_path)))
        nodes.append(dict(result, step=step, control=str(control_path), expanded=str(expanded_path)))
    qualified = [node for node in nodes if node['qualified']]
    retained = min(qualified, key=lambda n: (n['short_edits'], -n['swap_pairs'], n['step'])) if qualified else None
    stop_no_gain = len(nodes) >= 2 and not any(node['main_gain'] for node in nodes[-2:])
    result = {
        'status': 'completed', 'baseline': str(args.baseline), 'nodes': nodes,
        'retained': retained, 'retained_sha256': retained['checkpoint_sha256'] if retained else baseline['checkpoint_sha256'],
        'decision': 'retain_candidate' if retained else 'retain_parent',
        'stop_same_recipe': stop_no_gain,
        'scope': 'development selection only; no sealed-test or human-listening pass',
        'selector_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
