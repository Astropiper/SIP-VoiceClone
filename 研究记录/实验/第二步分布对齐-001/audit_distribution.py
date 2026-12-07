#!/usr/bin/env python3
"""Audit stage-2 training-row distribution against development question texts.

Reads one or more JSONL manifests and reports aggregate distributions only:
duration bins, text length, source/session concentration, and character or
pinyin n-gram coverage of development texts.  No audio, weights, or raw
transcripts are written.

Standard library only.  Pinyin coverage is optional and uses pypinyin when it
is importable (on the server, point --pinyin-site at the SIP venv site-packages).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

FRAME_RATE = 50.0  # 20 ms HuBERT/acoustic frames
DURATION_EDGES = [0.0, 1.3, 2.0, 3.0, 5.0, 8.0, 12.0, math.inf]
DURATION_LABELS = ['<1.3', '1.3-2', '2-3', '3-5', '5-8', '8-12', '>12']
CHAR_EDGES = [0, 8, 12, 16, 20, 30, 50, math.inf]
CHAR_LABELS = ['<8', '8-11', '12-15', '16-19', '20-29', '30-49', '>=50']


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def collect_texts(value) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ('text', 'prompt', 'sentence', 'content') and isinstance(item, str):
                found.append(item)
            else:
                found.extend(collect_texts(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(collect_texts(item))
    return found


def load_questions(path: Path) -> list[str]:
    if path.suffix == '.jsonl':
        return [row['text'] for row in load_jsonl(path) if isinstance(row.get('text'), str)]
    value = json.loads(path.read_text())
    texts = collect_texts(value)
    if not texts:
        raise ValueError(f'no question text found in {path}')
    return texts


def characters(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKC', text) if unicodedata.category(c)[0] in 'LN')


def row_seconds(row: dict) -> float | None:
    if isinstance(row.get('duration_s'), (int, float)) and row['duration_s'] > 0:
        return float(row['duration_s'])
    if isinstance(row.get('frames'), (int, float)) and row['frames'] > 0:
        return float(row['frames']) / FRAME_RATE
    return None


def row_source(row: dict) -> str:
    for key in ('source', 'source_session', 'source_id', 'session'):
        value = row.get(key)
        if value:
            return str(value)
    return 'unknown'


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[rank]


def binned(values: list[float], edges: list[float], labels: list[str]) -> dict:
    counts = Counter()
    for value in values:
        for index in range(len(labels)):
            if edges[index] <= value < edges[index + 1]:
                counts[labels[index]] += 1
                break
    total = sum(counts.values())
    return {label: {'n': counts.get(label, 0),
                    'pct': round(100.0 * counts.get(label, 0) / total, 3) if total else None}
            for label in labels}


def coverage_summary(train_texts: list[str], questions: list[str], space: str, pinyin=None) -> dict | None:
    if space == 'pinyin' and pinyin is None:
        return None
    tokenize = (lambda text: characters(text)) if space == 'char' else (lambda text: pinyin(text))
    train_uni, train_bi = Counter(), Counter()
    for text in train_texts:
        tokens = tokenize(text)
        for index, token in enumerate(tokens):
            train_uni[token] += 1
            if index + 1 < len(tokens):
                train_bi[(token, tokens[index + 1])] += 1
    q_uni, q_bi = Counter(), Counter()
    per_question = []
    unknown_tokens = Counter()
    for text in questions:
        tokens = tokenize(text)
        if not tokens:
            continue
        for token in tokens:
            q_uni[token] += 1
            if token not in train_uni:
                unknown_tokens[token] += 1
        for index in range(len(tokens) - 1):
            q_bi[(tokens[index], tokens[index + 1])] += 1
        known_uni = sum(token in train_uni for token in tokens)
        known_bi = sum((tokens[i], tokens[i + 1]) in train_bi for i in range(len(tokens) - 1))
        per_question.append({
            'chars': len(tokens),
            'unigram_known_pct': round(100.0 * known_uni / len(tokens), 3),
            'bigram_known_pct': round(100.0 * known_bi / max(1, len(tokens) - 1), 3),
        })
    total_uni = sum(q_uni.values()) or 1
    total_bi = sum(q_bi.values()) or 1
    covered_uni = sum(count for key, count in q_uni.items() if key in train_uni)
    covered_bi = sum(count for key, count in q_bi.items() if key in train_bi)
    return {
        'space': space,
        'train_unigram_types': len(train_uni),
        'train_bigram_types': len(train_bi),
        'question_unigram_types': len(q_uni),
        'question_bigram_types': len(q_bi),
        'unigram_token_coverage_pct': round(100.0 * covered_uni / total_uni, 3),
        'bigram_token_coverage_pct': round(100.0 * covered_bi / total_bi, 3),
        'questions': len(per_question),
        'unigram_known_pct_median': round(statistics.median(row['unigram_known_pct'] for row in per_question), 3) if per_question else None,
        'bigram_known_pct_median': round(statistics.median(row['bigram_known_pct'] for row in per_question), 3) if per_question else None,
        'unknown_tokens': sorted(unknown_tokens),
    }


def summarize(label: str, path: Path, rows: list[dict], questions: list[str], pinyin) -> dict:
    pairs = []
    for row in rows:
        text = characters(row.get('text', ''))
        seconds = row_seconds(row)
        if text and seconds is not None:
            pairs.append((text, seconds))
    texts = [text for text, _ in pairs]
    seconds = [seconds for _, seconds in pairs]
    chars = [len(text) for text in texts]
    rates = [len(text) / seconds for text, seconds in pairs]
    sources = Counter(row_source(row) for row in rows)
    source_counts = sorted(sources.values(), reverse=True)
    total_rows = len(rows)
    hhi = sum((count / total_rows) ** 2 for count in sources.values()) if total_rows else None
    top10 = sum(source_counts[:10]) / total_rows if total_rows else None
    segments = []
    for row in rows:
        text = row.get('text', '')
        segments.append(sum(1 for part in text.replace('!', '。').replace('?', '。').replace('；', '。').replace(';', '。').split('。') if part.strip()))

    summary = {
        'label': label,
        'path': str(path),
        'sha256': sha256_file(path),
        'rows': total_rows,
        'rows_with_duration': len(seconds),
        'seconds_audio': round(sum(seconds), 3) if seconds else None,
        'duration_s': {
            'mean': round(statistics.mean(seconds), 3) if seconds else None,
            'median': round(statistics.median(seconds), 3) if seconds else None,
            'p10': percentile(seconds, 10),
            'p90': percentile(seconds, 90),
            'min': min(seconds) if seconds else None,
            'max': max(seconds) if seconds else None,
            'bins': binned(seconds, DURATION_EDGES, DURATION_LABELS),
        },
        'chars': {
            'mean': round(statistics.mean(chars), 3) if chars else None,
            'median': statistics.median(chars) if chars else None,
            'p10': percentile(chars, 10),
            'p90': percentile(chars, 90),
            'bins': binned(chars, CHAR_EDGES, CHAR_LABELS),
        },
        'chars_per_second': {
            'mean': round(statistics.mean(rates), 3) if rates else None,
            'median': round(statistics.median(rates), 3) if rates else None,
        },
        'segments_per_row': {
            'mean': round(statistics.mean(segments), 3) if segments else None,
            'median': statistics.median(segments) if segments else None,
        },
        'sources': {
            'unique': len(sources),
            'rows_per_source_mean': round(total_rows / len(sources), 3) if sources else None,
            'rows_per_source_median': statistics.median(source_counts) if source_counts else None,
            'rows_per_source_max': max(source_counts) if source_counts else None,
            'top10_share': round(top10, 4) if top10 is not None else None,
            'hhi': round(hhi, 5) if hhi is not None else None,
        },
        'coverage': {
            'char': coverage_summary(texts, questions, 'char'),
            'pinyin': coverage_summary(texts, questions, 'pinyin', pinyin),
        },
    }
    return summary


def comparison(summaries: dict[str, dict]) -> dict:
    labels = list(summaries)
    result = {}
    for i, left in enumerate(labels):
        for right in labels[i + 1:]:
            a, b = summaries[left], summaries[right]
            bins = {}
            for kind in ('duration_s', 'chars'):
                a_bins = a.get(kind, {}).get('bins', {})
                b_bins = b.get(kind, {}).get('bins', {})
                diffs = {label: round((a_bins.get(label, {}).get('pct') or 0) - (b_bins.get(label, {}).get('pct') or 0), 3)
                         for label in sorted(set(a_bins) | set(b_bins))}
                bins[kind] = {'pct_diff': diffs,
                              'max_abs_pct_diff': max((abs(value) for value in diffs.values()), default=None)}
            result[f'{left} vs {right}'] = {
                'rows': [a['rows'], b['rows']],
                'mean_duration_diff_s': round((a['duration_s']['mean'] or 0) - (b['duration_s']['mean'] or 0), 3)
                if a['duration_s']['mean'] is not None and b['duration_s']['mean'] is not None else None,
                'bins': bins,
                'source_hhi_diff': round((a['sources']['hhi'] or 0) - (b['sources']['hhi'] or 0), 5),
            }
    return result


def parse_manifest(value: str) -> tuple[str, Path]:
    if '=' in value:
        label, path = value.split('=', 1)
    else:
        path = value
        label = Path(path).parent.name
    return label, Path(path).expanduser()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', action='append', required=True,
                        help='label=path (repeatable); JSONL rows with text, duration_s or frames, source')
    parser.add_argument('--questions', required=True, help='development question JSON or JSONL')
    parser.add_argument('--out', help='write JSON here; otherwise print to stdout')
    parser.add_argument('--pinyin-site', help='optional sys.path entry containing pypinyin')
    args = parser.parse_args()

    pinyin = None
    if args.pinyin_site:
        sys.path.insert(0, args.pinyin_site)
    try:
        from pypinyin import Style, lazy_pinyin
        pinyin = lambda text: lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True, tone_sandhi=True)  # noqa: E731
    except ImportError:
        pinyin = None

    questions = load_questions(Path(args.questions).expanduser())
    summaries = {}
    for value in args.manifest:
        label, path = parse_manifest(value)
        if label in summaries:
            raise ValueError(f'duplicate label: {label}')
        summaries[label] = summarize(label, path, load_jsonl(path), questions, pinyin)

    result = {
        'questions': {'path': args.questions, 'count': len(questions),
                      'chars': sum(len(characters(text)) for text in questions)},
        'pinyin_available': pinyin is not None,
        'manifests': summaries,
        'comparison': comparison(summaries),
    }
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.out:
        Path(args.out).write_text(payload)
        print(f'wrote {args.out}')
    else:
        print(payload, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
