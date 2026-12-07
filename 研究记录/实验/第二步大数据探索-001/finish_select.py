#!/usr/bin/env python3
"""Resume the interrupted expansion selection: reconstruct the deterministic
candidate list, verify the already-written MFA corpus, run MFA, parse
character boundaries and write aligned.pt."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path('/data/wsl/语音信息合成')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_large as P


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve(strict=True)
    os.environ['HOME'] = str(out)
    os.environ['TMPDIR'] = str(out / 'tmp')
    os.environ['MFA_ROOT_DIR'] = str(out / 'mfa-state')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache')
    for folder in (out / 'tmp', out / 'mfa-state', out / 'cache'):
        folder.mkdir(mode=0o700, exist_ok=True)
    log_path = out / 'resume.log'

    def log(message):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {message}'
        print(line, flush=True)
        with log_path.open('a') as stream:
            stream.write(line + '\n')

    assert P.sha256_file(P.OLD) == P.OLD_SHA
    old = torch.load(P.OLD, weights_only=True, map_location='cpu')
    old_rows, old_vocab = old['rows'], old['vocab']
    manifest = P.load_jsonl(P.MANIFEST)
    full = P.load_jsonl(P.FULL)
    by_segment = {row['segment_id']: row for row in full}
    dev = P.load_jsonl(P.DEV)
    dev_chars = {P.characters(row['text']) for row in dev}
    dev_pcm = {row['pcm_sha256'] for row in dev}
    split = P.load_jsonl(P.SPLIT)
    excluded_sources = {row['source_session'] for row in split if row.get('split') != 'train'}
    excluded_sources |= {row['source'] for row in dev}

    old_segments, old_pcm, old_sha, old_texts = set(), set(), set(), set()
    for row in old_rows:
        source_row = manifest[int(row['id'])]
        assert source_row['source'] == row['source'] and P.characters(source_row['text']) == row['text']
        assert old['source_hashes'][row['id']] == source_row['sha256']
        full_row = by_segment[source_row['segment_id']]
        old_segments.add(full_row['segment_id']); old_pcm.add(full_row['pcm_sha256'])
        old_sha.add(full_row['sha256']); old_texts.add(row['text'])

    mfa_chars = {line.split()[0] for line in P.MFA_DICT.read_text().splitlines() if line.strip()}
    candidates = list(full)
    random.seed(P.SEED)
    random.shuffle(candidates)
    per_source = {}
    seen_chars, seen_pcm, seen_sha, seen_seg = set(old_texts), set(old_pcm), set(old_sha), set(old_segments)
    selected = []
    for row in candidates:
        if len(selected) >= P.TARGET_TOTAL - len(old_rows):
            break
        if row['source'] in excluded_sources or '封存' in row['source'] + row['audio']:
            continue
        try:
            P.verify_audio(row)
        except RuntimeError:
            continue
        if not (1.3 <= row['duration_s'] <= 12.0) or not P.chinese_check(row):
            continue
        chars = P.characters(row['text'])
        if not P.all_cjk(chars) or any(c not in mfa_chars for c in chars):
            continue
        if any(SequenceMatcher(None, chars, text, autojunk=False).ratio() >= .85 for text in dev_chars):
            continue
        if (chars in seen_chars or row['pcm_sha256'] in seen_pcm or row['sha256'] in seen_sha
                or row['segment_id'] in seen_seg):
            continue
        if per_source.get(row['source'], 0) >= P.PER_SOURCE:
            continue
        per_source[row['source']] = per_source.get(row['source'], 0) + 1
        seen_chars.add(chars); seen_pcm.add(row['pcm_sha256']); seen_sha.add(row['sha256']); seen_seg.add(row['segment_id'])
        selected.append(row)
    log(f'selected reconstructed={len(selected)}')

    speaker_names, info = {}, {}
    missing = 0
    for row in selected:
        chars = P.characters(row['text'])
        speaker = speaker_names.setdefault(row['source'], f'S{len(speaker_names):04d}')
        folder = out / 'corpus' / speaker
        folder.mkdir(mode=0o700, exist_ok=True)
        uid = row['segment_id']
        wav, lab = folder / f'{uid}.wav', folder / f'{uid}.lab'
        if not wav.exists():
            with sf.SoundFile(row['audio']) as stream:
                pcm = stream.read(dtype='int16')
            sf.write(wav, pcm, 16000, subtype='PCM_16')
            missing += 1
        if not lab.exists() or lab.read_text().strip() != ' '.join(chars):
            lab.write_text(' '.join(chars) + '\n')
        with sf.SoundFile(wav) as stream:
            assert (stream.samplerate, stream.channels, stream.subtype) == (16000, 1, 'PCM_16')
        info[uid] = {'row': row, 'speaker': speaker, 'chars': chars, 'pinyin': P.pinyin(chars)}
        assert len(info[uid]['pinyin']) == len(chars)
    log(f'corpus verified={len(info)} repaired={missing}')

    config = out / 'mfa-config.yaml'
    config.write_text(f'language: unknown\ntemporary_directory: {out}/mfa-state\nuse_postgres: false\nclean: true\nnum_jobs: 8\n')
    mfa_out = out / 'mfa-output'
    mfa_out.mkdir(mode=0o700, exist_ok=True)
    env = os.environ.copy()
    env['PATH'] = str(P.MFA_BIN.parent) + ':' + env.get('PATH', '')
    command = [str(P.MFA_BIN), 'align', str(out / 'corpus'), str(P.MFA_DICT), str(P.MFA_MODEL), str(mfa_out),
               '--config_path', str(config), '--output_format', 'json', '--clean']
    log('mfa start ' + ' '.join(command))
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=3600)
    log(f'mfa exit={result.returncode}')
    if result.returncode:
        log('mfa stderr ' + result.stderr[-3000:])
        (out / 'mfa-stderr.txt').write_text(result.stderr[-20000:])
        raise RuntimeError('mfa_failed')

    aligned, parse_reject = [], {}
    for uid, item in info.items():
        row, chars = item['row'], item['chars']
        path = mfa_out / item['speaker'] / f'{uid}.json'
        if not path.exists():
            parse_reject[uid] = 'missing'; continue
        data = json.loads(path.read_text())
        tier = data.get('tiers', {}).get('words', {})
        entries = [e for e in tier.get('entries', []) if len(e) == 3 and str(e[2]).strip()
                   and str(e[2]) not in ('<eps>', 'sil', 'sp')]
        if len(entries) != len(chars) or [str(e[2]) for e in entries] != list(chars):
            parse_reject[uid] = 'label'; continue
        spans = [(float(e[0]), float(e[1])) for e in entries]
        duration = float(row['duration_s'])
        if not all(math.isfinite(a) and math.isfinite(b) and 0 <= a < b <= duration + .08 for a, b in spans):
            parse_reject[uid] = 'span'; continue
        bounds = [0.0]
        ok = True
        for index in range(len(spans) - 1):
            end, start = spans[index][1], spans[index + 1][0]
            if start > end:
                bounds.append((end + start) / 2)
            elif start == end:
                bounds.append(end)
            else:
                ok = False; break
        if not ok:
            parse_reject[uid] = 'overlap'; continue
        bounds.append(duration)
        with sf.SoundFile(row['audio']) as stream:
            n = 1 + (len(stream) - 400) // 320
        frames = [P.bound_frame(t, n) for t in bounds]
        frames[0], frames[-1] = 0, n
        durations = [frames[i + 1] - frames[i] for i in range(len(frames) - 1)]
        if any(d <= 0 for d in durations):
            parse_reject[uid] = 'zero'; continue
        aligned.append({'id': f'full-{row["segment_id"]}', 'text': chars, 'source': row['source'],
                        'audio': row['audio'], 'source_sha256': row['sha256'],
                        'tokens': item['pinyin'], 'durations': torch.tensor(durations, dtype=torch.long),
                        'frames': n})
    log(f'aligned={len(aligned)} rejected={len(parse_reject)}')
    total = len(old_rows) + len(aligned)
    assert total >= P.TARGET_MIN, f'only {total} rows'
    observed = {token for item in aligned for token in item['tokens']}
    new_tokens = sorted(observed - set(old_vocab))
    torch.save({'old_rows': old_rows, 'new_rows': aligned, 'old_vocab': old_vocab,
                'new_tokens': new_tokens, 'center': old['center'], 'scale': old['scale'],
                'contract': old['contract'], 'old_source_hashes': old['source_hashes'],
                'full_sha256': P.sha256_file(P.FULL), 'manifest_sha256': P.MANIFEST_SHA,
                'seed': P.SEED, 'selection': selected, 'parse_rejection': parse_reject}, out / 'aligned.pt')
    summary = {'status': 'completed', 'old_rows': len(old_rows), 'new_rows': len(aligned), 'total': total,
               'old_vocab': len(old_vocab), 'new_tokens': len(new_tokens), 'vocab': len(old_vocab) + len(new_tokens),
               'sources_old': len({r['source'] for r in old_rows}), 'sources_new': len({r['source'] for r in aligned}),
               'seconds_audio': round(sum(r['duration_s'] for r in selected), 3),
               'frames': sum(r['frames'] for r in aligned),
               'parse_rejections': {k: sum(v == k for v in parse_reject.values()) for k in sorted(set(parse_reject.values()))},
               'aligned_sha256': P.sha256_file(out / 'aligned.pt'), 'full_sha256': P.sha256_file(P.FULL),
               'corpus_repaired': missing, 'mfa_command': ' '.join(command)}
    P.write_json(out / 'select-summary.json', summary)
    log('SUMMARY ' + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
