#!/usr/bin/env python3
"""Expand the stage-2 aligned cache while preserving all 1,448 existing rows.

Two subcommands run in different runtimes:
  select  CPU runtime: natural selection from the audited 20,304-row pool,
          MFA character alignment, writes aligned.pt and selection evidence.
  extract GPU runtime: frozen Chinese HuBERT layer-12 targets, writes
          data/control.pt and data/expanded.pt plus numeric summaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path('/data/wsl/语音信息合成')
OLD = ROOT / '实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt'
MANIFEST = ROOT / '实验/字音扩量-task21-ncZLmW/training-private.jsonl'
FULL = ROOT / '实验/还原训练数据-机筛-002/full-train.jsonl'
DEV = ROOT / '实验/整句续练对照-001/cases.jsonl'
SPLIT = ROOT / '实验/首轮-001/场次划分.jsonl'
AUDIO_POOL = ROOT / '实验/全库训练数据-001/train-A-all'
MFA_BIN = ROOT / '实验/细标时对照-TnFFoA/mfa-tools/env/bin/mfa'
MFA_DICT = ROOT / '实验/细标时对照-TnFFoA/mfa-assets/mandarin_china_mfa.dict'
MFA_MODEL = ROOT / '实验/细标时对照-TnFFoA/mfa-assets/mandarin_mfa.zip'
HUBERT = ROOT / '模型/chinese-hubert-base-fce03754'

OLD_SHA = '38b4ec595cfe47410b06fc143e8d1b8505a4c8b14e5d7cc28c448d7b8e897b0b'
SIP_SITE = '/data/wsl/语音信息合成/程序/SIP-VoiceClone/venv-cu121/lib/python3.12/site-packages'
MANIFEST_SHA = '9401e441e3f12f53169103a40725ca41b71f8316e3b0dc91075c2f80b8f759fc'
FULL_ROWS = 20304
TARGET_TOTAL = 8000
TARGET_MIN = 6000
SEED = 20261207
PER_SOURCE = 20
FIRST_FRAME = 199.5 / 16000
FRAME_STEP = 0.02
CAP_FRAMES = 640

sys.path.insert(0, '/data/wsl/语音信息合成/程序/SIP-VoiceClone')
sys.path.insert(0, str(ROOT / '实验/第二步开发试跑-YxdwIB'))
sys.path.insert(0, str(ROOT / '程序/SIP-VoiceClone'))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def characters(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKC', text) if unicodedata.category(c)[0] in 'LN')


def all_cjk(text: str) -> bool:
    return bool(text) and all(c.isdecimal() or unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in text)


def chinese_check(row: dict) -> bool:
    chars = characters(row['text'])
    return (sum(unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in chars) >= 6
            and all(c.isdecimal() or unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in chars))


def verify_audio(row: dict) -> None:
    path = Path(row['audio']).resolve()
    if path.parent != AUDIO_POOL.resolve() or path.suffix != '.flac':
        raise RuntimeError('audio_outside_pool')
    if sha256_file(path) != row['sha256']:
        raise RuntimeError('audio_sha')
    with sf.SoundFile(path) as stream:
        if (stream.samplerate, stream.channels, stream.subtype) != (16000, 1, 'PCM_16'):
            raise RuntimeError('audio_fmt')
        if abs(len(stream) / 16000 - row['duration_s']) >= .002:
            raise RuntimeError('audio_dur')
        pcm = stream.read(dtype='int16').astype('<i2', copy=False).tobytes()
    if hashlib.sha256(b'16000\0' + pcm).hexdigest() != row['pcm_sha256']:
        raise RuntimeError('audio_pcm_sha')


def bound_frame(t: float, n: int) -> int:
    return max(0, min(n, math.ceil((t - FIRST_FRAME) / FRAME_STEP)))



def pinyin(chars: str) -> list[str]:
    if SIP_SITE not in sys.path:
        sys.path.insert(0, SIP_SITE)
    from pypinyin import Style, lazy_pinyin
    return lazy_pinyin(chars, style=Style.TONE3, neutral_tone_with_five=True, tone_sandhi=True)


def select(args: argparse.Namespace) -> int:
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.umask(0o077)
    random.seed(SEED)
    log_path = out / 'select.log'

    def log(message):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {message}'
        print(line, flush=True)
        with log_path.open('a') as stream:
            stream.write(line + '\n')

    os.environ['HOME'] = str(out)
    os.environ['TMPDIR'] = str(out / 'tmp')
    os.environ['MFA_ROOT_DIR'] = str(out / 'mfa-state')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache')
    for folder in (out / 'tmp', out / 'mfa-state', out / 'cache'):
        folder.mkdir(mode=0o700, exist_ok=True)

    log(f'start out={out}')
    assert sha256_file(OLD) == OLD_SHA, 'old cache changed'
    assert sha256_file(MANIFEST) == MANIFEST_SHA, 'manifest changed'
    old = torch.load(OLD, weights_only=True, map_location='cpu')
    old_rows, old_vocab = old['rows'], old['vocab']
    assert len(old_rows) == 1448 and len(old_vocab) == 893
    manifest = load_jsonl(MANIFEST)
    assert len(manifest) == 1536
    full = load_jsonl(FULL)
    assert len(full) == FULL_ROWS
    by_segment = {row['segment_id']: row for row in full}
    dev = load_jsonl(DEV)
    dev_chars = {characters(row['text']) for row in dev}
    dev_pcm = {row['pcm_sha256'] for row in dev}
    dev_sha = {row['sha256'] for row in dev}
    split = load_jsonl(SPLIT)
    excluded_sources = {row['source_session'] for row in split if row.get('split') != 'train'}
    excluded_sources |= {row['source'] for row in dev}
    log(f'excluded_sources={sorted(excluded_sources)}')

    # Prove the old rows are the same rows in the frozen T21 manifest and full pool.
    old_ids = {int(row['id']) for row in old_rows}
    assert len(old_ids) == len(old_rows)
    old_segments, old_pcm, old_sha, old_texts = set(), set(), set(), set()
    for row in old_rows:
        source_row = manifest[int(row['id'])]
        assert source_row['source'] == row['source'], 'old source mismatch'
        assert characters(source_row['text']) == row['text'], 'old text mismatch'
        assert old['source_hashes'][row['id']] == source_row['sha256'], 'old source hash mismatch'
        full_row = by_segment[source_row['segment_id']]
        old_segments.add(full_row['segment_id'])
        old_pcm.add(full_row['pcm_sha256'])
        old_sha.add(full_row['sha256'])
        old_texts.add(row['text'])
    log(f'old rows verified={len(old_rows)} sources={len({r["source"] for r in old_rows})}')

    mfa_chars = {line.split()[0] for line in MFA_DICT.read_text().splitlines() if line.strip()}
    candidates = list(full)
    random.shuffle(candidates)
    per_source: dict[str, int] = {}
    seen_chars, seen_pcm, seen_sha, seen_seg = set(old_texts), set(old_pcm), set(old_sha), set(old_segments)
    selected, rejection = [], {}

    def reject(row, reason):
        rejection[row['segment_id']] = reason

    for row in candidates:
        if len(selected) >= TARGET_TOTAL - len(old_rows):
            break
        if row['source'] in excluded_sources or '封存' in row['source'] + row['audio']:
            reject(row, 'excluded_source')
            continue
        try:
            verify_audio(row)
        except RuntimeError as error:
            reject(row, 'audio_' + str(error))
            continue
        if not (1.3 <= row['duration_s'] <= 12.0):
            reject(row, 'duration')
            continue
        if not chinese_check(row):
            reject(row, 'not_chinese')
            continue
        chars = characters(row['text'])
        if not all_cjk(chars) or any(c not in mfa_chars for c in chars):
            reject(row, 'oov')
            continue
        if any(SequenceMatcher(None, chars, text, autojunk=False).ratio() >= .85 for text in dev_chars):
            reject(row, 'near_dev_text')
            continue
        if (chars in seen_chars or row['pcm_sha256'] in seen_pcm or row['sha256'] in seen_sha
                or row['segment_id'] in seen_seg):
            reject(row, 'duplicate')
            continue
        if per_source.get(row['source'], 0) >= PER_SOURCE:
            reject(row, 'source_cap')
            continue
        per_source[row['source']] = per_source.get(row['source'], 0) + 1
        seen_chars.add(chars); seen_pcm.add(row['pcm_sha256']); seen_sha.add(row['sha256']); seen_seg.add(row['segment_id'])
        selected.append(row)
    log(f'new selected={len(selected)} total={len(old_rows)+len(selected)} rejections={len(rejection)}')
    if len(old_rows) + len(selected) < TARGET_MIN:
        raise RuntimeError('insufficient naturally eligible rows')

    # MFA corpus for new rows only.
    corpus, mfa_out = out / 'corpus', out / 'mfa-output'
    corpus.mkdir(mode=0o700); mfa_out.mkdir(mode=0o700)
    speaker_names, info = {}, {}
    for row in selected:
        chars = characters(row['text'])
        speaker = speaker_names.setdefault(row['source'], f'S{len(speaker_names):04d}')
        folder = corpus / speaker
        folder.mkdir(mode=0o700, exist_ok=True)
        uid = row['segment_id']
        with sf.SoundFile(row['audio']) as stream:
            pcm = stream.read(dtype='int16')
        sf.write(folder / f'{uid}.wav', pcm, 16000, subtype='PCM_16')
        (folder / f'{uid}.lab').write_text(' '.join(chars) + '\n')
        info[uid] = {'row': row, 'speaker': speaker, 'chars': chars, 'pinyin': pinyin(chars)}
        assert len(info[uid]['pinyin']) == len(chars)
    config = out / 'mfa-config.yaml'
    config.write_text(f'language: unknown\ntemporary_directory: {out}/mfa-state\nuse_postgres: false\nclean: true\nnum_jobs: 8\n')
    env = os.environ.copy()
    env['PATH'] = str(MFA_BIN.parent) + ':' + env.get('PATH', '')
    command = [str(MFA_BIN), 'align', str(corpus), str(MFA_DICT), str(MFA_MODEL), str(mfa_out),
               '--config_path', str(config), '--output_format', 'json', '--clean']
    log('mfa start ' + ' '.join(command))
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=3600)
    log(f'mfa exit={result.returncode}')
    if result.returncode:
        log('mfa stderr ' + result.stderr[-2000:])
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
        frames = [bound_frame(t, n) for t in bounds]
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
    if total < TARGET_MIN:
        raise RuntimeError(f'only {total} aligned rows')
    observed = {token for item in aligned for token in item['tokens']}
    new_tokens = sorted(observed - set(old_vocab))
    torch.save({'old_rows': old_rows, 'new_rows': aligned, 'old_vocab': old_vocab,
                'new_tokens': new_tokens, 'center': old['center'], 'scale': old['scale'],
                'contract': old['contract'], 'old_source_hashes': old['source_hashes'],
                'full_sha256': sha256_file(FULL), 'manifest_sha256': MANIFEST_SHA,
                'seed': SEED, 'rejection': rejection, 'parse_rejection': parse_reject}, out / 'aligned.pt')
    summary = {'status': 'completed', 'old_rows': len(old_rows), 'new_rows': len(aligned), 'total': total,
               'old_vocab': len(old_vocab), 'new_tokens': len(new_tokens), 'vocab': len(old_vocab) + len(new_tokens),
               'sources_old': len({r['source'] for r in old_rows}),
               'sources_new': len({r['source'] for r in aligned}),
               'seconds_audio': round(sum(r['duration_s'] for r in selected), 3),
               'frames': sum(r['frames'] for r in aligned),
               'rejections': {k: sum(v == k for v in rejection.values()) for k in sorted(set(rejection.values()))},
               'parse_rejections': {k: sum(v == k for v in parse_reject.values()) for k in sorted(set(parse_reject.values()))},
               'aligned_sha256': sha256_file(out / 'aligned.pt'), 'full_sha256': sha256_file(FULL),
               'protocol_sha256': sha256_file(config), 'mfa_command': ' '.join(command)}
    write_json(out / 'select-summary.json', summary)
    log('SUMMARY ' + json.dumps(summary, ensure_ascii=False))
    return 0


def extract(args: argparse.Namespace) -> int:
    from features import LayerEncoder
    from tts.data import load_clean_waveforms
    from tts.hubert import load_hubert

    out = args.out.resolve()
    source = out / 'aligned.pt'
    data_dir = out / 'data'
    data_dir.mkdir(mode=0o700, exist_ok=True)
    cache = torch.load(source, map_location='cpu', weights_only=True)
    old_rows, new_rows, old_vocab = cache['old_rows'], cache['new_rows'], cache['old_vocab']
    vocab = list(old_vocab) + list(cache['new_tokens'])
    idmap = {token: index for index, token in enumerate(vocab)}
    device = torch.device('cuda')
    hub = LayerEncoder(load_hubert(HUBERT, device), 12)
    extracted = []
    try:
        for index, row in enumerate(new_rows, 1):
            waveform, _ = load_clean_waveforms(Path(row['audio']))
            with torch.inference_mode():
                features, length = hub(waveform.unsqueeze(0).to(device), torch.tensor([waveform.numel()], device=device))
            features = features[0, :int(length)].float().cpu().half()
            if features.shape != (row['frames'], 768) or not bool(features.isfinite().all()):
                raise RuntimeError(f'feature mismatch {row["id"]}: {tuple(features.shape)} vs {row["frames"]}')
            extracted.append({'id': row['id'], 'text': row['text'], 'source': row['source'],
                              'tokens': torch.tensor([idmap[t] for t in row['tokens']], dtype=torch.long),
                              'features': features, 'durations': row['durations']})
            if index % 512 == 0:
                print(json.dumps({'extracted': index, 'total': len(new_rows)}), flush=True)
    finally:
        del hub
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    source_hashes = dict(cache['old_source_hashes'])
    for row, raw in zip(extracted, new_rows, strict=True):
        source_hashes[row['id']] = raw['source_sha256']
    base = {'vocab': vocab, 'center': cache['center'], 'scale': cache['scale'], 'contract': cache['contract'],
            'full_sha256': cache['full_sha256'], 'training_source_sha256': MANIFEST_SHA,
            'source_hashes': source_hashes}
    torch.save({**base, 'rows': old_rows}, data_dir / 'control.pt')
    torch.save({**base, 'rows': old_rows + extracted}, data_dir / 'expanded.pt')

    def tb(t):
        return t.contiguous().numpy().tobytes()
    old_bad = 0
    for index, (before, after) in enumerate(zip(old_rows, torch.load(data_dir / 'control.pt', weights_only=True)['rows'], strict=True)):
        if not (before['id'] == after['id'] and before['text'] == after['text'] and before['source'] == after['source']
                and tb(before['tokens']) == tb(after['tokens']) and tb(before['durations']) == tb(after['durations'])
                and tb(before['features']) == tb(after['features'])):
            old_bad += 1
    structural_bad = []
    for index, row in enumerate(torch.load(data_dir / 'expanded.pt', weights_only=True)['rows']):
        if row['tokens'].numel() != row['durations'].numel() or int(row['durations'].sum()) != row['features'].shape[0]:
            structural_bad.append(index)
    summary = {'status': 'completed', 'old_rows': len(old_rows), 'new_rows': len(extracted),
               'total': len(old_rows) + len(extracted), 'vocab': len(vocab),
               'old_vocab_prefix_unchanged': vocab[:len(old_vocab)] == old_vocab,
               'old_rows_bitwise_mismatch': old_bad, 'structural_bad': structural_bad[:20],
               'sources': len({r['source'] for r in old_rows + extracted}),
               'frames': sum(int(r['durations'].sum()) for r in old_rows + extracted),
               'seconds_audio': round(sum(int(r['durations'].sum()) for r in old_rows + extracted) * .02, 3),
               'control_sha256': sha256_file(data_dir / 'control.pt'),
               'expanded_sha256': sha256_file(data_dir / 'expanded.pt'),
               'aligned_sha256': sha256_file(source)}
    write_json(out / 'extract-summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if old_bad or structural_bad:
        raise RuntimeError('cache verification failed')
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('select', 'extract'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    return select(args) if args.mode == 'select' else extract(args)


if __name__ == '__main__':
    raise SystemExit(main())
