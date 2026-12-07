#!/usr/bin/env python3
"""Independent verification of the stage-2 expanded cache.

Reads the frozen 1,448-row source cache and the freshly built control/expanded
caches, then re-checks every acceptance property without trusting the
preparation script's own summary:

* old 1,448 rows preserved bit-for-bit in both new caches;
* 893-token vocabulary prefix, shared expanded vocabulary, normalization and
  contract identical to the frozen source;
* per-row token/duration/feature structure, finiteness, frame sums and
  text->token consistency;
* provenance of every row back to the machine-screened pool, plus duplicate
  detection on source path / PCM digest / source digest / text;
* development source and near-text isolation;
* the frozen selection rules re-applied to the recorded selection, and every
  MFA parse rejection accounted for.

All private material (audio paths, transcripts) stays on the server; this file
emits only counts, digests and booleans.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import torch

# ---- constants mirror prepare_large.py / finish_select.py ----
ROOT = Path('/data/wsl/语音信息合成')
OLD = ROOT / '实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt'
DATA = ROOT / '实验/第二步大数据探索-T28-001/prepared/data'
ALIGNED = ROOT / '实验/第二步大数据探索-T28-001/prepared/aligned.pt'
MANIFEST = ROOT / '实验/字音扩量-task21-ncZLmW/training-private.jsonl'
FULL = ROOT / '实验/还原训练数据-机筛-002/full-train.jsonl'
DEV = ROOT / '实验/整句续练对照-001/cases.jsonl'
SPLIT = ROOT / '实验/首轮-001/场次划分.jsonl'
MFA_DICT = ROOT / '实验/细标时对照-TnFFoA/mfa-assets/mandarin_china_mfa.dict'
MFA_MODEL = ROOT / '实验/细标时对照-TnFFoA/mfa-assets/mandarin_mfa.zip'
MFA_CONFIG = ROOT / '实验/第二步大数据探索-T28-001/prepared/mfa-config.yaml'

OLD_SHA = '38b4ec595cfe47410b06fc143e8d1b8505a4c8b14e5d7cc28c448d7b8e897b0b'
MANIFEST_SHA = '9401e441e3f12f53169103a40725ca41b71f8316e3b0dc91075c2f80b8f759fc'
FULL_ROWS = 20304
SEED = 20261207
PER_SOURCE = 20
FIRST_FRAME = 199.5 / 16000
FRAME_STEP = 0.02

# ensure pypinyin and other deps are importable
SIP_SITE = '/data/wsl/语音信息合成/程序/SIP-VoiceClone/venv-cu121/lib/python3.12/site-packages'
sys.path.insert(0, SIP_SITE)

# ---- helpers ----
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def characters(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKC', text) if unicodedata.category(c)[0] in 'LN')


def all_cjk(text: str) -> bool:
    return bool(text) and all(
        c.isdecimal() or unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in text
    )


def chinese_check(row: dict) -> bool:
    chars = characters(row['text'])
    return (
        sum(unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in chars) >= 6
        and all(c.isdecimal() or unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in chars)
    )


def tb(t: torch.Tensor) -> bytes:
    return t.contiguous().numpy().tobytes()


def bound_frame(t: float, n: int) -> int:
    return max(0, min(n, math.ceil((t - FIRST_FRAME) / FRAME_STEP)))


def pinyin(chars: str) -> list[str]:
    from pypinyin import Style, lazy_pinyin
    return lazy_pinyin(chars, style=Style.TONE3, neutral_tone_with_five=True, tone_sandhi=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA, help='data directory with control.pt/expanded.pt')
    args = parser.parse_args()

    start_ts = time.time()

    # ---- load all artifacts ----
    assert sha256_file(OLD) == OLD_SHA, 'OLD cache sha mismatch'
    old = torch.load(OLD, weights_only=True, map_location='cpu')
    old_rows, old_vocab = old['rows'], old['vocab']
    assert len(old_rows) == 1448 and len(old_vocab) == 893

    ctrl_path = args.data / 'control.pt'
    exp_path = args.data / 'expanded.pt'
    assert ctrl_path.exists() and exp_path.exists(), 'control/expanded missing'
    ctrl = torch.load(ctrl_path, weights_only=True, map_location='cpu')
    exp = torch.load(exp_path, weights_only=True, map_location='cpu')
    assert ALIGNED.exists(), 'aligned.pt missing'
    aligned = torch.load(ALIGNED, weights_only=True, map_location='cpu')

    manifest = load_jsonl(MANIFEST)
    assert len(manifest) == 1536 and sha256_file(MANIFEST) == MANIFEST_SHA
    full = load_jsonl(FULL)
    assert len(full) == FULL_ROWS
    full_by_seg = {row['segment_id']: row for row in full}

    dev = load_jsonl(DEV)
    dev_chars = {characters(row['text']) for row in dev}
    dev_sources = {row['source'] for row in dev}

    split = load_jsonl(SPLIT)
    excluded_sources = {row['source_session'] for row in split if row.get('split') != 'train'}
    excluded_sources |= dev_sources

    mfa_chars = {line.split()[0] for line in MFA_DICT.read_text().splitlines() if line.strip()}

    # ---- provenance for old rows (via manifest + full) ----
    old_meta = []  # (audio, pcm, sha, text, seg, source)
    for row in old_rows:
        idx = int(row['id'])
        src = manifest[idx]
        assert src['source'] == row['source'], f'old source mismatch {idx}'
        assert characters(src['text']) == row['text'], f'old text mismatch {idx}'
        assert old['source_hashes'][row['id']] == src['sha256'], f'old sha mismatch {idx}'
        fr = full_by_seg[src['segment_id']]
        old_meta.append((src['audio'], fr['pcm_sha256'], src['sha256'], row['text'],
                         src['segment_id'], src['source']))

    # ---- provenance for new rows (from aligned) ----
    new_rows = aligned['new_rows']
    new_meta = []
    for nr in new_rows:
        seg = nr['id'][5:]  # 'full-'+seg
        fr = full_by_seg[seg]
        assert fr['source'] == nr['source'], f'new source mismatch {seg}'
        assert characters(fr['text']) == nr['text'], f'new text mismatch {seg}'
        assert fr['sha256'] == nr['source_sha256'], f'new sha mismatch {seg}'
        assert fr['audio'] == nr['audio'], f'new audio mismatch {seg}'
        assert exp['source_hashes'][nr['id']] == fr['sha256'], f'new source_hashes mismatch {seg}'
        new_meta.append((nr['audio'], fr['pcm_sha256'], fr['sha256'], nr['text'],
                         seg, nr['source']))

    # ---- 1. vocabulary & contract / normalization ----
    assert ctrl['vocab'] == exp['vocab'], 'control/expanded vocab differ'
    assert exp['vocab'][:len(old_vocab)] == old_vocab, 'vocab prefix changed'
    new_tokens = exp['vocab'][len(old_vocab):]
    assert new_tokens == aligned['new_tokens'], 'aligned new_tokens mismatch'
    for k in ('center', 'scale'):
        assert tb(old[k]) == tb(ctrl[k]) == tb(exp[k]), f'{k} not bitwise identical'
    assert old['contract'] == ctrl['contract'] == exp['contract'], 'contract mismatch'
    assert ctrl['training_source_sha256'] == exp['training_source_sha256'] == MANIFEST_SHA
    assert ctrl['full_sha256'] == exp['full_sha256'] == sha256_file(FULL)

    # ---- 2. old rows bitwise preserved ----
    for i in range(len(old_rows)):
        a, c, e = old_rows[i], ctrl['rows'][i], exp['rows'][i]
        assert a['id'] == c['id'] == e['id']
        assert a['text'] == c['text'] == e['text']
        assert a['source'] == c['source'] == e['source']
        assert tb(a['tokens']) == tb(c['tokens']) == tb(e['tokens'])
        assert tb(a['durations']) == tb(c['durations']) == tb(e['durations'])
        assert a['features'].shape == c['features'].shape == e['features'].shape
        assert tb(a['features']) == tb(c['features']) == tb(e['features'])

    # ---- 3. control rows exactly old ----
    assert len(ctrl['rows']) == len(old_rows)

    # ---- 4. structural checks on both caches ----
    def structural_check(rows, label):
        bad = []
        for i, r in enumerate(rows):
            if r['tokens'].numel() != r['durations'].numel():
                bad.append((i, 'len_mismatch'))
            if int(r['durations'].sum()) != r['features'].shape[0]:
                bad.append((i, 'dur_sum'))
            if r['features'].shape[1] != 768:
                bad.append((i, 'dim'))
            if r['tokens'].dtype != torch.int64:
                bad.append((i, 'tokens_dtype'))
            if r['durations'].dtype != torch.int64:
                bad.append((i, 'durations_dtype'))
            if r['features'].dtype != torch.float16:
                bad.append((i, 'features_dtype'))
            if not bool(r['features'].isfinite().all()):
                bad.append((i, 'features_nonfinite'))
            if int(r['durations'].min()) <= 0:
                bad.append((i, 'zero_dur'))
            if int(r['tokens'].min()) < 0 or int(r['tokens'].max()) >= len(exp['vocab']):
                bad.append((i, 'token_range'))
        if bad:
            raise AssertionError(f'{label} structural bad: {bad[:20]}')
        return bad

    structural_check(ctrl['rows'], 'control')
    structural_check(exp['rows'], 'expanded')

    # ---- 5. text-token consistency ----
    idmap = {t: i for i, t in enumerate(exp['vocab'])}
    text_token_bad = []
    for r in exp['rows']:
        py = pinyin(r['text'])
        if [idmap[t] for t in py] != r['tokens'].tolist():
            text_token_bad.append(r['id'])
    assert not text_token_bad, f'text-token mismatch: {text_token_bad[:10]}'

    # ---- 6. duplicate detection across ALL rows ----
    all_meta = old_meta + new_meta
    for idx, key in enumerate(('audio', 'pcm_sha256', 'sha256', 'text')):
        values = [m[idx] for m in all_meta]
        dup = [v for v, c in Counter(values).items() if c > 1]
        assert not dup, f'duplicate {key}: {dup[:5]}'
    # segment ids also unique
    segs = [m[4] for m in all_meta]
    assert len(set(segs)) == len(segs), 'duplicate segment_id'

    # ---- 7. dev source/near-text isolation ----
    # no source in excluded
    all_sources = [m[5] for m in all_meta]
    bad_src = [s for s in all_sources if s in excluded_sources]
    assert not bad_src, f'rows from excluded source: {bad_src[:5]}'
    # no near-dev text (only new rows expected; old already verified zero)
    near_dev_new = 0
    for m in new_meta:
        if any(SequenceMatcher(None, m[3], t, autojunk=False).ratio() >= 0.85 for t in dev_chars):
            near_dev_new += 1
    assert near_dev_new == 0, f'new rows near dev text: {near_dev_new}'

    # ---- 8. MFA selection re-eligibility & parse rejection accounting ----
    selection = aligned['selection']
    parse_rej = aligned['parse_rejection']

    # recompute eligibility on selection
    sel_segs = set()
    per_src = {}
    seen_text = {m[3] for m in old_meta}
    seen_pcm = {m[1] for m in old_meta}
    seen_sha = {m[2] for m in old_meta}
    seen_seg = {m[4] for m in old_meta}
    elig_bad = []
    for i, row in enumerate(selection):
        seg = row['segment_id']
        if seg in sel_segs:
            elig_bad.append((i, 'dup_seg_in_selection'))
        sel_segs.add(seg)
        chars = characters(row['text'])
        if row['source'] in excluded_sources or '封存' in row['source'] + row['audio']:
            elig_bad.append((i, 'excluded_source'))
        if not (1.3 <= row['duration_s'] <= 12.0):
            elig_bad.append((i, 'duration'))
        if not chinese_check(row):
            elig_bad.append((i, 'not_chinese'))
        if not all_cjk(chars) or any(c not in mfa_chars for c in chars):
            elig_bad.append((i, 'oov'))
        if any(SequenceMatcher(None, chars, t, autojunk=False).ratio() >= 0.85 for t in dev_chars):
            elig_bad.append((i, 'near_dev'))
        if chars in seen_text or row['pcm_sha256'] in seen_pcm or row['sha256'] in seen_sha or seg in seen_seg:
            elig_bad.append((i, 'duplicate'))
        per_src[row['source']] = per_src.get(row['source'], 0) + 1
        if per_src[row['source']] > PER_SOURCE:
            elig_bad.append((i, 'source_cap'))
        seen_text.add(chars); seen_pcm.add(row['pcm_sha256']); seen_sha.add(row['sha256']); seen_seg.add(seg)
    assert not elig_bad, f'selection eligibility failures: {elig_bad[:10]}'

    # accounting: selection = new_rows + parse_rejection
    new_segs = {nr['id'][5:] for nr in new_rows}
    rej_segs = set(parse_rej.keys())
    assert len(selection) == len(new_rows) + len(parse_rej), 'selection count mismatch'
    assert new_segs | rej_segs == sel_segs, 'parse rejection union mismatch'
    assert not (new_segs & rej_segs), 'overlap between new and rejected'

    # ---- 9. new rows order matches expanded ----
    assert len(exp['rows']) == len(old_rows) + len(new_rows)
    for i, (nr, er) in enumerate(zip(new_rows, exp['rows'][len(old_rows):])):
        assert nr['id'] == er['id'], f'order id mismatch {i}'
        assert nr['source'] == er['source'], f'order source mismatch {i}'
        assert nr['text'] == er['text'], f'order text mismatch {i}'
        assert tb(nr['durations']) == tb(er['durations']), f'order dur mismatch {i}'

    # ---- 10. source_hashes coverage ----
    # prepare_large.extract writes one shared base table (old + new) into both
    # caches, so control.pt carries a superset. Expanded must cover exactly its
    # rows; both tables must be identical and complete for every row they hold.
    for row in ctrl['rows']:
        assert row['id'] in ctrl['source_hashes'], f'missing source_hash {row["id"]}'
    for row in exp['rows']:
        assert row['id'] in exp['source_hashes'], f'missing source_hash {row["id"]}'
    assert ctrl['source_hashes'] == exp['source_hashes'], 'source_hash tables differ'
    assert len(exp['source_hashes']) == len(exp['rows']), 'expanded source_hash count mismatch'

    # ---- 11. file digests ----
    full_sha = sha256_file(FULL)
    man_sha = sha256_file(MANIFEST)
    mfa_dict_sha = sha256_file(MFA_DICT)
    mfa_model_sha = sha256_file(MFA_MODEL)
    mfa_cfg_sha = sha256_file(MFA_CONFIG)
    ctrl_sha = sha256_file(ctrl_path)
    exp_sha = sha256_file(exp_path)
    aligned_sha = sha256_file(ALIGNED)

    # ---- 12. timing from logs ----
    select_log = ROOT / '实验/第二步大数据探索-T28-001/prepared/select.log'
    resume_log = ROOT / '实验/第二步大数据探索-T28-001/prepared/resume.log'
    select_start = select_done = mfa_start = mfa_done = None
    if select_log.exists():
        lines = select_log.read_text().strip().splitlines()
        if lines:
            select_start = lines[0][1:20]
            select_done = lines[-1][1:20] if lines[-1].startswith('[') else select_start
    if resume_log.exists():
        lines = resume_log.read_text().strip().splitlines()
        for l in lines:
            if 'mfa start' in l:
                mfa_start = l[1:20]
        if mfa_done is None and ALIGNED.exists():
            mfa_done = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ALIGNED.stat().st_mtime))

    elapsed_select = None
    if select_start and select_done:
        t1 = time.mktime(time.strptime(select_start, '%Y-%m-%d %H:%M:%S'))
        t2 = time.mktime(time.strptime(select_done, '%Y-%m-%d %H:%M:%S'))
        elapsed_select = round(t2 - t1, 1)
    elapsed_mfa = None
    if mfa_start and mfa_done:
        t1 = time.mktime(time.strptime(mfa_start, '%Y-%m-%d %H:%M:%S'))
        t2 = time.mktime(time.strptime(mfa_done, '%Y-%m-%d %H:%M:%S'))
        elapsed_mfa = round(t2 - t1, 1)
    elapsed_extract = None
    if ALIGNED.exists() and (args.data / 'expanded.pt').exists():
        t1 = ALIGNED.stat().st_mtime
        t2 = (args.data / 'expanded.pt').stat().st_mtime
        if t2 >= t1:
            elapsed_extract = round(t2 - t1, 1)

    # ---- 13. summary (de-identified) ----
    total_seconds_audio = round(sum(int(r['durations'].sum()) for r in exp['rows']) * 0.02, 3)
    sessions = len({r['source'] for r in exp['rows']})
    parse_rej_counts = dict(Counter(parse_rej.values()))
    select_rej_log = {}
    if select_log.exists():
        for l in select_log.read_text().splitlines():
            if 'rejections=' in l:
                import re
                m = re.search(r'rejections=(\d+)', l)
                if m:
                    select_rej_log['initial_rejections'] = int(m.group(1))

    summary = {
        'verified': True,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'old_rows': len(old_rows),
        'new_rows': len(new_rows),
        'total_rows': len(exp['rows']),
        'old_vocab': len(old_vocab),
        'new_tokens': len(new_tokens),
        'vocab_size': len(exp['vocab']),
        'sessions': sessions,
        'seconds_audio': total_seconds_audio,
        'frames': sum(int(r['durations'].sum()) for r in exp['rows']),
        'new_token_count': len(new_tokens),
        'parse_rejections': parse_rej_counts,
        'initial_selections': len(selection),
        'final_new_rows': len(new_rows),
        'elapsed_select_sec': elapsed_select,
        'elapsed_mfa_sec': elapsed_mfa,
        'elapsed_extract_sec': elapsed_extract,
        'initial_rejections': select_rej_log.get('initial_rejections'),
        'elapsed_verify_sec': round(time.time() - start_ts, 1),
        'control_sha256': ctrl_sha,
        'expanded_sha256': exp_sha,
        'aligned_sha256': aligned_sha,
        'old_sha256': OLD_SHA,
        'full_sha256': full_sha,
        'manifest_sha256': man_sha,
        'mfa_dict_sha256': mfa_dict_sha,
        'mfa_model_sha256': mfa_model_sha,
        'mfa_config_sha256': mfa_cfg_sha,
        'seed': SEED,
        'per_source_cap': PER_SOURCE,
    }

    # write outputs
    write_json(args.data / 'verify.json', summary)
    # also write compact summary.json (de-identified stats + sha)
    summary_path = args.data / 'summary.json'
    write_json(summary_path, summary)

    # print de-identified summary
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())