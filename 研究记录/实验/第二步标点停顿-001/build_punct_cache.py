#!/usr/bin/env python3
"""Rebuild the 7,941-row stage-2 cache with punctuation tokens.

The original cache strips punctuation and hides each inter-character pause in
the adjacent character durations.  This script keeps the same HuBERT features
but rebuilds the token sequence and per-token durations so that:

  * punctuation emitted by ``tts.text.tokenize_text`` is its own token;
  * the acoustic gap around that punctuation is assigned to that token;
  * every token has at least one 20 ms frame and durations still sum to the
    exact feature length.

Rows that cannot be mapped cleanly (numbers/Latin/alignment mismatch) keep
their original punctuation-free token sequence, so no row is silently dropped.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import torch

ROOT = Path('/data/wsl/语音信息合成')
T28 = ROOT / '实验/第二步大数据探索-T28-001'
FULL = ROOT / '实验/还原训练数据-机筛-002/full-train.jsonl'
ALIGNED = T28 / 'prepared/aligned.pt'
EXPANDED = T28 / 'prepared/data/expanded.pt'
MFA = T28 / 'prepared/mfa-output'
FIRST_FRAME = 199.5 / 16000
FRAME_STEP = 0.02

sys.path.insert(0, str(ROOT / '程序/SIP-VoiceClone'))
sys.path.insert(0, str(T28 / 'code'))
from tts.text import tokenize_text  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def bound_frame(t: float, n: int) -> int:
    return max(0, min(n, math.ceil((t - FIRST_FRAME) / FRAME_STEP)))


def is_cjk(ch: str) -> bool:
    return '\u3400' <= ch <= '\u9fff'


def is_punct(ch: str) -> bool:
    return unicodedata.category(ch).startswith('P')


def events_for(text: str) -> list[tuple[str, str]] | None:
    """Return [('char', pinyin) | ('punct', token)] or None if not clean."""
    normalized = unicodedata.normalize('NFKC', text)
    tokens = tokenize_text(text)
    events: list[tuple[str, str]] = []
    index = 0
    for ch in normalized:
        if ch.isspace():
            continue
        if is_punct(ch):
            if index >= len(tokens):
                return None
            token = tokens[index]
            index += 1
            if token.isalnum():
                return None
            events.append(('punct', token))
        elif is_cjk(ch):
            if index >= len(tokens):
                return None
            token = tokens[index]
            index += 1
            if not token.isalnum():
                return None
            events.append(('char', token))
        else:
            return None
    if index != len(tokens):
        return None
    return events


def load_mfa(path: Path) -> list[tuple[float, float]] | None:
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None
    tier = data.get('tiers', {}).get('words', {})
    entries = [e for e in tier.get('entries', []) if len(e) == 3 and str(e[2]).strip()
               and str(e[2]) not in ('<eps>', 'sil', 'sp')]
    try:
        return [(float(e[0]), float(e[1])) for e in entries]
    except Exception:
        return None


def tile(slots: list[list], n: int) -> tuple[list[list], str | None]:
    """Make slots cover [0, n] without gaps or overlaps.

    Each slot is [token, start, end].  Adjacent gaps are given to the earlier
    slot; this is the same convention as the original cache's midpoint split,
    except that punctuation gaps are already explicit slots.
    """
    slots = [slot[:] for slot in slots]
    if not slots:
        return slots, 'no_slots'
    slots.sort(key=lambda slot: (slot[1], slot[2]))
    slots[0][1] = 0
    for index in range(len(slots) - 1):
        left, right = slots[index], slots[index + 1]
        if left[2] < right[1]:
            left[2] = right[1]
        elif left[2] > right[1]:
            right[1] = left[2]
            if right[1] >= right[2]:
                return slots, 'overlap'
    slots[-1][2] = n
    for slot in slots:
        if slot[2] <= slot[1]:
            return slots, 'zero_span'
    return slots, None


def split_group(tokens: list[str], start: int, end: int) -> tuple[list[list], str | None]:
    """Split one punctuation gap into >=1-frame slots.

    If the gap cannot give every punctuation mark a frame, the surplus marks
    are omitted from *training* (they produced no acoustic pause).  Inference
    still sees every punctuation mark; this only avoids inventing a frame that
    the training audio does not contain.
    """
    gap = end - start
    if gap <= 0:
        return [], None
    count = min(len(tokens), gap)
    tokens = tokens[:count]
    base, extra = divmod(gap, count)
    output = []
    cursor = start
    for index, token in enumerate(tokens):
        length = base + (1 if index < extra else 0)
        output.append([token, cursor, cursor + length])
        cursor += length
    return output, None


def rebuild_row(row: dict, source: dict, spans: list[tuple[float, float]], n: int,
                vocab_prefix: list[str]) -> tuple[list[str], list[int], str | None]:
    events = events_for(source['text'])
    if events is None:
        return [], [], 'text_not_clean'
    chars = [token for kind, token in events if kind == 'char']
    if len(chars) != len(spans):
        return [], [], 'mfa_count'
    char_spans = {}
    char_index = 0
    for kind, token in events:
        if kind == 'char':
            start, end = spans[char_index]
            char_spans[char_index] = (bound_frame(start, n), bound_frame(end, n))
            char_index += 1

    # Build one slot per character and one slot per run of punctuation.
    slots: list[list] = []
    event_index = 0
    char_index = 0
    while event_index < len(events):
        kind, token = events[event_index]
        if kind == 'char':
            start, end = char_spans[char_index]
            slots.append([token, start, end])
            char_index += 1
            event_index += 1
            continue
        run = []
        while event_index < len(events) and events[event_index][0] == 'punct':
            run.append(events[event_index][1])
            event_index += 1
        prev_end = char_spans[char_index - 1][1] if char_index > 0 else 0
        next_start = char_spans[char_index][0] if char_index < len(char_spans) else n
        group, error = split_group(run, prev_end, next_start)
        if error:
            return [], [], error
        slots.extend(group)
        # The next character slot will start at next_start; the group consumes
        # [prev_end, next_start], so no extra gap remains.
    slots, error = tile(slots, n)
    if error:
        return [], [], error
    tokens = [slot[0] for slot in slots]
    durations = [slot[2] - slot[1] for slot in slots]
    if any(duration <= 0 for duration in durations):
        return [], [], 'nonpositive'
    if sum(durations) != n:
        return [], [], 'sum_mismatch'
    return tokens, durations, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)

    aligned = torch.load(ALIGNED, map_location='cpu', weights_only=True)
    expanded = torch.load(EXPANDED, map_location='cpu', weights_only=True)
    old_rows = expanded['rows'][:len(aligned['old_rows'])]
    new_rows = expanded['rows'][len(aligned['old_rows']):]
    if len(old_rows) != len(aligned['old_rows']) or len(new_rows) != len(aligned['new_rows']):
        raise SystemExit('expanded/aligned row count mismatch')
    if [row['id'] for row in new_rows] != [row['id'] for row in aligned['new_rows']]:
        raise SystemExit('new row order mismatch')

    full = {json.loads(line)['segment_id']: json.loads(line)
            for line in FULL.read_text().splitlines() if line.strip()}
    mfa_paths = {Path(path).stem: Path(path)
                 for path in glob.glob(str(MFA / 'S*' / '*.json'))}

    old_vocab = list(expanded['vocab'])
    vocab = list(old_vocab)
    token_to_id = {token: index for index, token in enumerate(vocab)}
    rebuilt_tokens: list[list[str]] = []
    rebuilt_durations: list[list[int]] = []
    rejected = Counter()
    punctuation = Counter()
    kept_original = 0

    for index, row in enumerate(new_rows):
        if args.limit and index >= args.limit:
            break
        sid = row['id'].removeprefix('full-')
        source = full.get(sid)
        path = mfa_paths.get(sid)
        spans = load_mfa(path) if path is not None else None
        n = int(row['features'].shape[0])
        if source is None or spans is None:
            rejected['missing_source_or_mfa'] += 1
            rebuilt_tokens.append([])
            rebuilt_durations.append([])
            continue
        tokens, durations, error = rebuild_row(row, source, spans, n, old_vocab)
        if error:
            rejected[error] += 1
            rebuilt_tokens.append([])
            rebuilt_durations.append([])
            continue
        rebuilt_tokens.append(tokens)
        rebuilt_durations.append(durations)
        punctuation.update(token for token in tokens if not token.isalnum())

    # Append every punctuation token seen in the clean rows.  The old vocab
    # prefix stays byte-for-byte unchanged so parent embeddings can be reused.
    for token in sorted(punctuation):
        if token not in token_to_id:
            token_to_id[token] = len(vocab)
            vocab.append(token)

    out_rows = list(old_rows)
    for row, tokens, durations in zip(new_rows, rebuilt_tokens, rebuilt_durations):
        if not tokens:
            out_rows.append(row)
            kept_original += 1
            continue
        if len(tokens) != len(durations) or sum(durations) != int(row['features'].shape[0]):
            raise SystemExit(f'bad rebuilt row {row["id"]}')
        if any(token not in token_to_id for token in tokens):
            raise SystemExit(f'unknown token in {row["id"]}')
        out_rows.append({
            'id': row['id'], 'text': row['text'], 'source': row['source'],
            'tokens': torch.tensor([token_to_id[token] for token in tokens], dtype=torch.long),
            'features': row['features'],
            'durations': torch.tensor(durations, dtype=torch.long),
        })

    for row in out_rows:
        if row['tokens'].numel() != row['durations'].numel():
            raise SystemExit(f'token/duration length mismatch {row["id"]}')
        if int(row['durations'].sum()) != int(row['features'].shape[0]):
            raise SystemExit(f'frame sum mismatch {row["id"]}')
        if int(row['durations'].min()) <= 0:
            raise SystemExit(f'zero duration {row["id"]}')

    cache = {key: value for key, value in expanded.items() if key != 'rows'}
    cache['vocab'] = vocab
    cache['rows'] = out_rows
    cache['punct_build'] = {
        'source_expanded_sha256': sha256_file(EXPANDED),
        'source_aligned_sha256': sha256_file(ALIGNED),
        'old_rows': len(old_rows),
        'new_rows': len(new_rows),
        'rebuilt_new_rows': sum(bool(tokens) for tokens in rebuilt_tokens),
        'kept_original_new_rows': kept_original,
        'old_vocab': len(old_vocab),
        'vocab': len(vocab),
        'punctuation_types': len(punctuation),
        'punctuation_counts': dict(sorted(punctuation.items())),
        'rejections': dict(sorted(rejected.items())),
        'rebuild_rule': 'punctuation keeps its own token; the MFA gap around it is its duration; rows that cannot map cleanly keep original tokens',
    }
    torch.save(cache, args.out / 'punct.pt')
    summary = {**cache['punct_build'], 'punct_sha256': sha256_file(args.out / 'punct.pt'),
               'rows': len(out_rows), 'frames': sum(int(row['durations'].sum()) for row in out_rows)}
    write_json(args.out / 'build-summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
