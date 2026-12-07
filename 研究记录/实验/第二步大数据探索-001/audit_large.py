#!/usr/bin/env python3
"""Independent audit of a score_large.py development evaluation.

The official long-utterance edit count in score_text.py is computed on the
whole rendered file against the whole ASR transcript.  Segment-level edits are
stored separately for flags.  This audit verifies both: the official metric
against scores-private.json/summary.json, and the segment-level metric as a
separate sensitivity check.  It also verifies denominators, swap pairs, and
audio identities.  It never trains or re-runs ASR.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import soundfile as sf

BREAKS = re.compile(r'[。！？!?；;]+')
PUNCT = set(
    '，。！？、；：…—·“”‘’《》〈〉【】「」『』（）()[]{}<>'
    "!?.,;:'\"-_/\\|@#$%^&*+=`~ "
)


def normalize(text: str) -> str:
    return ''.join(ch for ch in str(text or '').strip().lower() if not ch.isspace() and ch not in PUNCT)


def distance(reference: str, hypothesis: str) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--evaluator', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    score = args.score.resolve(strict=True)
    summary = json.loads((score / 'summary.json').read_text())
    saved = json.loads((score / 'scores-private.json').read_text())['rows']
    transcripts = json.loads((score / 'transcripts-private.json').read_text())
    if summary.get('status') != 'completed':
        raise ValueError('incomplete scoring')
    identities = {
        'checkpoint_sha256': sha256_file(args.checkpoint),
        'data_sha256': sha256_file(args.data),
        'evaluator_sha256': sha256_file(args.evaluator),
    }
    for key, value in identities.items():
        if summary.get(key) != value:
            raise ValueError(f'identity mismatch: {key}')

    recomputed = []
    official_mismatch = []
    sentence_mismatch = []
    for row in saved:
        text = normalize(row['text'])
        recognized = normalize(transcripts.get(row.get('audio'), ''))
        official_edits = distance(text, recognized)

        sentence = None
        segment_sum = None
        if row['kind'] == 'long':
            expected = [normalize(part) for part in BREAKS.split(row['text']) if normalize(part)]
            names = row.get('segments') or []
            actual = [normalize(transcripts.get(name, '')) for name in names]
            if len(actual) != len(expected):
                if row.get('rejected'):
                    actual = [''] * len(expected)
                else:
                    raise ValueError(f'long segment count mismatch: {row["id"]}')
            sentence = [distance(a, b) for a, b in zip(expected, actual, strict=True)]
            segment_sum = sum(sentence)
            if sentence != row.get('sentence_edits'):
                sentence_mismatch.append({'id': row['id'], 'recomputed': sentence,
                                          'stored': row.get('sentence_edits')})

        item = {'id': row['id'], 'kind': row['kind'], 'chars': len(text),
                'official_edits': official_edits, 'rejected': row.get('rejected')}
        if sentence is not None:
            item['sentence_edits'] = sentence
            item['segment_edits'] = segment_sum
            item['official_vs_segment_diff'] = official_edits - segment_sum
        if row['kind'] in ('swap', 'original_swap'):
            wanted, other = map(normalize, row['words'])
            item['target_only'] = wanted in recognized and other not in recognized
        if row.get('audio'):
            path = score / 'audio' / row['audio']
            info = sf.info(str(path))
            data, rate = sf.read(str(path), dtype='float32', always_2d=True)
            item['audio'] = {'rate': rate, 'seconds': info.frames / rate,
                             'peak': float(abs(data).max()), 'sha256': sha256_file(path)}
            if rate != 24000 or info.frames <= 0 or item['audio']['peak'] <= 0:
                raise ValueError(f'bad rendered audio: {path}')
        if official_edits != row['score']['edit_distance'] or len(text) != row['chars']:
            official_mismatch.append({'id': row['id'], 'recomputed': official_edits,
                                      'stored': row['score']['edit_distance'],
                                      'recomputed_chars': len(text), 'stored_chars': row['chars']})
        recomputed.append(item)

    def aggregate(kind):
        rows = [row for row in recomputed if row['kind'] == kind]
        return {'n': len(rows), 'edits': sum(row['official_edits'] for row in rows),
                'chars': sum(row['chars'] for row in rows)}

    swap_pairs = {}
    for row in recomputed:
        if row['kind'] == 'swap':
            pair = row['id'].rsplit('-', 1)[0]
            swap_pairs[pair] = swap_pairs.get(pair, True) and row['target_only']
    original_pairs = {}
    for row in recomputed:
        if row['kind'] == 'original_swap':
            pair = row['id'].split('-')[2]
            original_pairs[pair] = original_pairs.get(pair, True) and row['target_only']

    long_rows = [row for row in recomputed if row['kind'] == 'long']
    long_segment = {
        'edits': sum(row['segment_edits'] for row in long_rows),
        'official_edits': sum(row['official_edits'] for row in long_rows),
        'rows': [{'id': row['id'], 'official': row['official_edits'],
                  'segment': row['segment_edits'], 'diff': row['official_vs_segment_diff'],
                  'rejected': row['rejected']} for row in long_rows],
    }
    recomputed_summary = {'short': aggregate('short'), 'long': aggregate('long'), 'dev9': aggregate('dev9'),
                          'original_swap': aggregate('original_swap'), 'swap_pairs': swap_pairs,
                          'original_swap_pairs': original_pairs}
    checks = {
        'short': recomputed_summary['short']['edits'] == summary['aggregates']['short']['edits']
                 and recomputed_summary['short']['chars'] == summary['aggregates']['short']['chars'],
        'long': recomputed_summary['long']['edits'] == summary['aggregates']['long']['edits']
                and recomputed_summary['long']['chars'] == summary['aggregates']['long']['chars'],
        'dev9': recomputed_summary['dev9']['edits'] == summary['aggregates']['dev9']['edits'],
        'original_swap': recomputed_summary['original_swap']['edits'] == summary['aggregates']['original_swap']['edits'],
        'swap_pairs': recomputed_summary['swap_pairs'] == summary['aggregates']['swap_pairs'],
        'original_swap_pairs': recomputed_summary['original_swap_pairs'] == summary['aggregates']['original_swap_pairs'],
        'per_row_official': not official_mismatch,
        'per_row_segment': not sentence_mismatch,
    }
    if not all(checks.values()):
        raise ValueError(f'audit mismatch: {checks}; official={official_mismatch}; segment={sentence_mismatch}')
    result = {
        'verified': True,
        'score_dir': str(score),
        'identities': identities,
        'question_sha256': summary['question_sha256'],
        'recomputed': recomputed_summary,
        'long_sensitivity': long_segment,
        'checks': checks,
        'rows': len(recomputed),
        'scope': 'independent DP over saved private transcripts; official whole-file metric plus segment-level sensitivity; no ASR or model inference',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'verified': True, 'short': recomputed_summary['short'], 'dev9': recomputed_summary['dev9'],
                      'swap_pairs': sum(swap_pairs.values()), 'original_swap_pairs': sum(original_pairs.values()),
                      'long': recomputed_summary['long'], 'long_segment': long_segment['edits'],
                      'long_official_vs_segment_max_abs': max((abs(row['diff']) for row in long_segment['rows']), default=0)},
                     ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
