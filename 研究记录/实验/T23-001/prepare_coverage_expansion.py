#!/usr/bin/env python3
"""Prepare two aligned caches with a shared extended vocab (coverage arm).

Use the same pipeline as prepare_expansion.py but:
- keep original 507 rows unchanged in both caches;
- append newly observed pinyin from naturally eligible extra rows to the
  original 710 vocab, preserving all original token IDs;
- produce two caches under OUT:
    control.pt  (507 parent rows) and expanded.pt (all accepted rows);
  both carry the same new vocab, center, scale, contract.
Selection is based only on the 1536 train manifest, split metadata, audio
checks, MFA and dedup; no development/final question data is read.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
import unicodedata
from pathlib import Path

import soundfile as sf
import torch

# CPU-only python and existing pypinyin 0.55.0 are enforced below.
if torch.version.cuda is not None:
    raise RuntimeError('prepare_coverage requires CPU-only python')
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
sys.path.insert(0, '/data/wsl/语音信息合成/程序/SIP-VoiceClone/venv-cu121/lib/python3.12/site-packages')
import pypinyin
if pypinyin.__version__ != '0.55.0':
    raise RuntimeError('unexpected pypinyin version: ' + pypinyin.__version__)

# Paths (server-side)
ROOT = Path('/data/wsl/语音信息合成')
MANIFEST = ROOT / '实验/字音扩量-task21-ncZLmW/training-private.jsonl'
TARGETS = ROOT / '实验/字音扩量-task21-ncZLmW/targets.pt'
PARENT = ROOT / '实验/按字对齐-T22-7f3aC9-provenance/aligned-v2-provenance.pt'
AUDIO_POOL = ROOT / '实验/全库训练数据-001/train-A-all'
MFA_BIN = ROOT / '实验/细标时对照-TnFFoA/mfa-tools/env/bin/mfa'
MFA_DICT = ROOT / '实验/细标时对照-TnFFoA/mfa-assets/mandarin_china_mfa.dict'
MFA_MODEL_ZIP = ROOT / '实验/细标时对照-TnFFoA/mfa-assets/mandarin_mfa.zip'
SPLIT_FILE = ROOT / '实验/首轮-001/场次划分.jsonl'

EXPECTED = {
    'targets': '768589e5bade621810fba5dc20eed7de576ba9cf1ecfd75ecc03efac7148df57',
    'manifest': '9401e441e3f12f53169103a40725ca41b71f8316e3b0dc91075c2f80b8f759fc',
    'parent': '6abc5a86b12748016948f72930e262d745517dc557c33312bf2c3c54745faf22',
    'dict': '0881d4e338e26509d022992cb5b897ead24a176448f534481238cb3a7fe949f0',
    'model': 'c4c91c499ada0de35346481d4af69c7328075ddb0ce16a8cfb19fc74d0401199',
    'mfa_bin': '4898b98fdcb88488569ed93e2839d37bfe7d25637e4656134ab260a6acd12d85',
}

CONTRACT = {
    'encoder_id': 'hubert:TencentGameMate/chinese-hubert-base@fce0375452b1dd6c080ac3248d423d4d037bc831:sha256:2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8',
    'feature_id': 'hubert:TencentGameMate/chinese-hubert-base@fce0375452b1dd6c080ac3248d423d4d037bc831:sha256:2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8:layer-12:dim-768',
    'layer': 12, 'dim': 768, 'sample_rate': 16000, 'receptive_field': 400, 'stride': 320,
    'first_frame_seconds': 199.5/16000, 'frame_step_seconds': 0.02,
    'decoder_sha256': 'e11ea519843d6339072b03046011fd57e8d7f77c7f62c9c081d0a01940beabed',
}
FIRST_FRAME = CONTRACT['first_frame_seconds']
FRAME_STEP = CONTRACT['frame_step_seconds']
TARGET_TOTAL_MIN = 1000
TARGET_TOTAL_MAX = 1500


def require(c, msg):
    if not c:
        raise RuntimeError(msg)


def sha256_file(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def characters(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text) if unicodedata.category(c)[0] in 'LN')


def all_cjk(chars):
    return all(unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in chars)


def chinese_check(row):
    chars = characters(row['text'])
    return (sum(unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in chars) >= 6
            and all(c.isdecimal() or unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in chars))


def verify_audio(row, audio_dir):
    p = Path(row['audio']).resolve()
    require(p.parent == audio_dir.resolve() and p.suffix == '.flac', 'audio_outside_pool')
    require(sha256_file(p) == row['sha256'], 'audio_sha')
    with sf.SoundFile(p) as f:
        require((f.samplerate, f.channels, f.subtype) == (16000, 1, 'PCM_16'), 'audio_fmt')
        require(abs(len(f)/16000 - row['duration_s']) < .002, 'audio_dur')
        pcm = f.read(dtype='int16').astype('<i2', copy=False).tobytes()
    require(hashlib.sha256(b'16000\0'+pcm).hexdigest() == row['pcm_sha256'], 'audio_pcm_sha')


def bound_frame(t, n):
    return max(0, min(n, math.ceil((t - FIRST_FRAME)/FRAME_STEP)))


def to_pinyin(chars):
    from pypinyin import Style, lazy_pinyin
    return lazy_pinyin(chars, style=Style.TONE3, neutral_tone_with_five=True, tone_sandhi=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    require(root.is_dir(), 'root_bad')
    require(out.is_relative_to(root / '实验'), 'out_path')
    require(not out.exists(), 'out_exists')
    out.mkdir(mode=0o700, parents=True)
    os.umask(0o077)
    os.environ['HOME'] = str(out)
    os.environ['TMPDIR'] = str(out / 'tmp')
    os.environ['MFA_ROOT_DIR'] = str(out / 'mfa-state')
    os.environ['XDG_CACHE_HOME'] = str(out / 'cache')
    for d in (out / 'tmp', out / 'mfa-state', out / 'cache'):
        d.mkdir(mode=0o700)

    log_path = out / 'prepare.log'

    def log(msg):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
        print(line, flush=True)
        with log_path.open('a') as f:
            f.write(line + '\n')

    start = time.monotonic()
    rej_elig = rej_audio = rej_dedup = rej_parse = {}
    utt = spk_of = cfg = cmd = p = None
    try:
        log(f'start out={out}')
        require(sha256_file(TARGETS) == EXPECTED['targets'], 'targets_sha')
        require(sha256_file(MANIFEST) == EXPECTED['manifest'], 'manifest_sha')
        require(sha256_file(PARENT) == EXPECTED['parent'], 'parent_sha')
        for pth, k in ((MFA_DICT, 'dict'), (MFA_MODEL_ZIP, 'model'), (MFA_BIN, 'mfa_bin')):
            require(pth.exists() and sha256_file(pth) == EXPECTED[k], 'asset_sha:' + pth.name)

        parent = torch.load(PARENT, weights_only=True, map_location="cpu")
        require(parent['contract'] == CONTRACT, 'parent_contract')
        parent_vocab = parent['vocab']
        require(parent_vocab[:2] == ['<pad>', '<unk>'], 'parent_vocab_prefix')
        parent_center = parent['center']
        parent_scale = parent['scale']
        parent_source_hashes = parent['source_hashes']
        require(len(parent_source_hashes) == 507, 'parent_source_hashes_count')
        parent_rows = parent['rows']
        log(f'parent rows={len(parent_rows)} vocab={len(parent_vocab)} center/scale ok')

        # Parent row evidence (hash single values; preserves raw order/shape)
        parent_row_hash = hashlib.sha256()
        for r in parent_rows:
            feat_sha = hashlib.sha256(r['features'].contiguous().numpy().tobytes()).hexdigest()
            parent_row_hash.update(f"{r['id']}|{r['text']}|{r['tokens'].tolist()}|{r['durations'].tolist()}|{r['source']}|{feat_sha}".encode())
        parent_row_hash_val = parent_row_hash.hexdigest()
        log(f'parent_rows_evidence_sha256={parent_row_hash_val}')

        manifest = load_manifest(MANIFEST)
        require(len(manifest) == 1536, 'manifest_len')
        cache = torch.load(TARGETS, weights_only=True)
        require(cache['contract'] == CONTRACT, 'targets_contract')
        targets_rows = cache['rows']

        # Read split metadata only (no dev/final question content).
        excluded = set()
        if SPLIT_FILE.exists():
            split_rows = [json.loads(x) for x in SPLIT_FILE.read_text().splitlines() if x.strip()]
            excluded |= {s['source_session'] for s in split_rows if s.get('split') != 'train'}
        excluded.discard('')
        log(f'excluded_sources={sorted(excluded)}')
        require(not ({r['source'] for r in manifest} & excluded), 'manifest_has_excluded_source')

        parent_ids = {int(r['id']) for r in parent_rows}
        for k, v in parent_source_hashes.items():
            require(manifest[int(k)]['sha256'] == v, f'parent_source_hash_mismatch:{k}')
        candidate_indices = [i for i in range(len(manifest)) if i not in parent_ids]
        log(f'candidate extra count={len(candidate_indices)}')

        mfa_chars = {ln.split()[0] for ln in MFA_DICT.read_text().splitlines() if ln.strip()}
        rej_elig = {}
        rejection_reasons = {}
        eligible_indices = []
        for i in candidate_indices:
            row = manifest[i]
            reason = None
            if row['source'] in excluded or '封存' in (row['source'] + row['audio']):
                reason = 'excluded_source'
            elif not chinese_check(row):
                reason = 'not_chinese'
            else:
                chars = characters(row['text'])
                if not all_cjk(chars):
                    reason = 'non_cjk'
                elif any(c not in mfa_chars for c in chars):
                    reason = 'oov'
            if reason:
                rej_elig[reason] = rej_elig.get(reason, 0) + 1
                rejection_reasons[str(i)] = 'elig_' + reason
                continue
            eligible_indices.append(i)
        log(f'eligible after text filter={len(eligible_indices)} rej={rej_elig}')

        rej_audio = {}
        verified_indices = []
        for i in eligible_indices:
            row = manifest[i]
            try:
                verify_audio(row, AUDIO_POOL)
            except RuntimeError as e:
                rsn = 'audio_' + str(e)
                rej_audio[str(e)] = rej_audio.get(str(e), 0) + 1
                rejection_reasons[str(i)] = rsn
                continue
            n = targets_rows[i][1].shape[0]
            with sf.SoundFile(row['audio']) as f:
                exp = 1 + (len(f) - 400) // 320
            if n != exp:
                rej_audio['frame_mismatch'] = rej_audio.get('frame_mismatch', 0) + 1
                rejection_reasons[str(i)] = 'audio_frame_mismatch'
                continue
            verified_indices.append(i)
        log(f'verified after audio/frame={len(verified_indices)} rej={rej_audio}')

        parent_pcm = {manifest[i]['pcm_sha256'] for i in parent_ids}
        parent_sha = {manifest[i]['sha256'] for i in parent_ids}
        parent_seg = {manifest[i]['segment_id'] for i in parent_ids}
        seen_pcm, seen_sha, seen_seg = set(), set(), set()
        dedup_indices = []
        rej_dedup = {}
        for i in verified_indices:
            row = manifest[i]
            if row['pcm_sha256'] in parent_pcm or row['pcm_sha256'] in seen_pcm:
                rej_dedup['pcm_sha256'] = rej_dedup.get('pcm_sha256', 0) + 1
                rejection_reasons[str(i)] = 'dedup_pcm_sha256'
                continue
            if row['sha256'] in parent_sha or row['sha256'] in seen_sha:
                rej_dedup['sha256'] = rej_dedup.get('sha256', 0) + 1
                rejection_reasons[str(i)] = 'dedup_sha256'
                continue
            if row['segment_id'] in parent_seg or row['segment_id'] in seen_seg:
                rej_dedup['segment_id'] = rej_dedup.get('segment_id', 0) + 1
                rejection_reasons[str(i)] = 'dedup_segment_id'
                continue
            seen_pcm.add(row['pcm_sha256'])
            seen_sha.add(row['sha256'])
            seen_seg.add(row['segment_id'])
            dedup_indices.append(i)
        log(f'after dedup={len(dedup_indices)} rej={rej_dedup}')

        # Corpus includes all naturally-eligible extra rows; no vocab filtering.
        corpus = out / 'corpus'
        corpus.mkdir(mode=0o700)
        spk_of, utt = {}, {}
        for idx in dedup_indices:
            row = manifest[idx]
            src = row['source']
            if src not in spk_of:
                spk_of[src] = f'S{len(spk_of):04d}'
            spk = spk_of[src]
            sd = corpus / spk
            sd.mkdir(mode=0o700, exist_ok=True)
            uid = row['segment_id']
            dst = sd / f'{uid}.wav'
            with sf.SoundFile(row['audio']) as f:
                pcm = f.read(dtype='int16')
            sf.write(dst, pcm, 16000, subtype='PCM_16')
            with sf.SoundFile(dst) as f:
                require((f.samplerate, f.channels, f.subtype) == (16000, 1, 'PCM_16'), 'wav_fmt')
                require(abs(len(f) / 16000 - row['duration_s']) < .002, 'wav_dur')
            chars = characters(row['text'])
            (sd / f'{uid}.lab').write_text(' '.join(chars) + '\n')
            pinyin = to_pinyin(chars)
            require(len(pinyin) == len(chars), 'pinyin_len')
            utt[uid] = {'row': row, 'spk': spk, 'chars': chars, 'pinyin': pinyin,
                        'n': targets_rows[idx][1].shape[0], 'idx': idx}
        log(f'corpus utt={len(utt)} speakers={len(spk_of)}')

        mfa_out = out / 'mfa-output'
        mfa_out.mkdir(mode=0o700)
        cfg = out / 'mfa-config.yaml'
        cfg.write_text(f'language: unknown\ntemporary_directory: {out}/mfa-state\nuse_postgres: false\nclean: true\nnum_jobs: 2\n')
        env = os.environ.copy()
        env['PATH'] = str(MFA_BIN.parent) + ':' + env.get('PATH', '')
        cmd = [str(MFA_BIN), 'align', str(corpus), str(MFA_DICT), str(MFA_MODEL_ZIP), str(mfa_out),
               '--config_path', str(cfg), '--output_format', 'json', '--clean']
        log('mfa cmd=' + ' '.join(cmd))
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=5400)
        log(f'mfa exit={p.returncode}')
        if p.returncode:
            log('mfa stderr: ' + p.stderr[-2000:])
            raise RuntimeError('mfa_failed')

        rows_out, observed_pinyin, rej_parse = [], set(), {}
        for uid, info in utt.items():
            row, spk, chars, pinyin = info['row'], info['spk'], info['chars'], info['pinyin']
            n, idx = info['n'], info['idx']
            mf = mfa_out / spk / f'{uid}.json'
            if not mf.exists():
                rej_parse['missing'] = rej_parse.get('missing', 0) + 1
                rejection_reasons[str(idx)] = 'mfa_missing'
                continue
            try:
                data = json.loads(mf.read_text())
            except Exception:
                rej_parse['json'] = rej_parse.get('json', 0) + 1
                rejection_reasons[str(idx)] = 'mfa_json'
                continue
            tier = data.get('tiers', {}).get('words', {})
            if tier.get('type') != 'interval':
                rej_parse['no_words'] = rej_parse.get('no_words', 0) + 1
                rejection_reasons[str(idx)] = 'mfa_no_words'
                continue
            entries = [e for e in tier.get('entries', []) if len(e) == 3 and str(e[2]).strip()
                       and str(e[2]) not in ('<eps>', 'sil', 'sp')]
            if len(entries) != len(chars):
                rej_parse['count'] = rej_parse.get('count', 0) + 1
                rejection_reasons[str(idx)] = 'mfa_count'
                continue
            if [str(e[2]) for e in entries] != list(chars):
                rej_parse['label'] = rej_parse.get('label', 0) + 1
                rejection_reasons[str(idx)] = 'mfa_label'
                continue
            spans = [(float(e[0]), float(e[1])) for e in entries]
            dur = float(row['duration_s'])
            ok = all(math.isfinite(s) and math.isfinite(e) and 0 <= s < e <= dur + .08 for s, e in spans)
            if not ok:
                rej_parse['bad_span'] = rej_parse.get('bad_span', 0) + 1
                rejection_reasons[str(idx)] = 'mfa_bad_span'
                continue
            bounds = [0.0]
            for k in range(len(spans) - 1):
                e0, s1 = spans[k][1], spans[k + 1][0]
                if s1 > e0:
                    bounds.append((e0 + s1) / 2)
                elif s1 == e0:
                    bounds.append(e0)
                else:
                    ok = False
                    break
            if not ok:
                rej_parse['overlap'] = rej_parse.get('overlap', 0) + 1
                rejection_reasons[str(idx)] = 'mfa_overlap'
                continue
            bounds.append(dur)
            fb = [bound_frame(t, n) for t in bounds]
            fb[0] = 0
            fb[-1] = n
            durs = [fb[k + 1] - fb[k] for k in range(len(fb) - 1)]
            if any(d <= 0 for d in durs):
                rej_parse['zero'] = rej_parse.get('zero', 0) + 1
                rejection_reasons[str(idx)] = 'mfa_zero'
                continue
            observed_pinyin.update(pinyin)
            feat = targets_rows[idx][1]
            require(feat.shape == (n, 768) and feat.dtype == torch.float16, 'feat')
            rows_out.append({'id': str(idx), 'text': chars, 'tokens': pinyin, 'features': feat,
                             'durations': torch.tensor(durs, dtype=torch.long), 'source': row['source']})
        log(f'aligned={len(rows_out)} rej={rej_parse}')

        # Append only naturally observed new tokens to the original vocab;
        # all original token IDs stay unchanged.
        new_tokens = sorted(t for t in observed_pinyin if t not in set(parent_vocab))
        vocab = list(parent_vocab) + new_tokens
        idmap = {t: i for i, t in enumerate(vocab)}
        require(vocab[:710] == parent_vocab, 'original_vocab_ids_changed')
        for r in rows_out:
            ids = [idmap[t] for t in r['tokens']]
            require(len(ids) == r['durations'].numel(), 'punc_len')
            r['tokens'] = torch.tensor(ids, dtype=torch.long)
        log(f'extended vocab old={len(parent_vocab)} new={len(vocab)} appended={len(new_tokens)}')

        parent_final = [{'id': r['id'], 'text': r['text'], 'tokens': r['tokens'],
                         'features': r['features'], 'durations': r['durations'], 'source': r['source']}
                        for r in parent_rows]
        expanded_rows = parent_final + rows_out
        total = len(expanded_rows)
        log(f'total rows={total} (parent={len(parent_rows)} extra={len(rows_out)})')

        status = 'success'
        if total < TARGET_TOTAL_MIN:
            log(f'FAIL: total {total} < {TARGET_TOTAL_MIN}, refusing as formal expansion arm')
            status = 'refused_under_target'
        if total > TARGET_TOTAL_MAX:
            expanded_rows = expanded_rows[:TARGET_TOTAL_MAX]
            total = TARGET_TOTAL_MAX
            rows_out = expanded_rows[len(parent_rows):]
            log(f'capped to {TARGET_TOTAL_MAX}')
        require(parent_center is parent['center'] and parent_scale is parent['scale'], 'center_scale_not_original_objects')

        source_hashes_control = dict(parent_source_hashes)
        source_hashes_expanded = dict(parent_source_hashes)
        for r in rows_out:
            source_hashes_expanded[r['id']] = manifest[int(r['id'])]['sha256']

        def save_cache(path, rows, source_hashes):
            torch.save({
                'rows': rows, 'vocab': vocab, 'center': parent_center, 'scale': parent_scale,
                'contract': CONTRACT, 'training_source_sha256': EXPECTED['manifest'],
                'source_hashes': source_hashes,
            }, path)
            digest = sha256_file(path)
            log(f'{path.name} bytes={path.stat().st_size} sha256={digest}')
            return digest

        control_sha = save_cache(out / 'control.pt', parent_final, source_hashes_control)
        expanded_sha = save_cache(out / 'expanded.pt', expanded_rows, source_hashes_expanded)

        # Per-arm token ID coverage.
        def arm_ids(rows):
            s = set()
            for r in rows:
                s.update(int(x) for x in r['tokens'].tolist())
            return sorted(s)
        control_ids = arm_ids(parent_final)
        expanded_ids = arm_ids(expanded_rows)
        parent_ids_observed = arm_ids(parent_rows)
        (out / 'arm-token-ids.json').write_text(json.dumps({
            'control_ids': control_ids,
            'expanded_ids': expanded_ids,
            'original_parent_ids': parent_ids_observed,
            'control_ids_equal_parent': control_ids == parent_ids_observed,
            'new_ids_in_expanded': sorted(set(expanded_ids) - set(control_ids)),
            'new_tokens': new_tokens,
            'new_token_ids': [idmap[t] for t in new_tokens],
        }, ensure_ascii=False, indent=2))

        with (out / 'selected-private.jsonl').open('w') as f:
            for r in expanded_rows:
                f.write(json.dumps(manifest[int(r['id'])], ensure_ascii=False) + '\n')

        ok_ids = {int(r['id']) for r in expanded_rows}
        all_rej = {}
        for i in range(len(manifest)):
            key = str(i)
            if i in ok_ids:
                all_rej[key] = 'accepted'
            elif i in parent_ids:
                all_rej[key] = 'parent_accepted'
            else:
                all_rej[key] = rejection_reasons.get(key, 'rejected_unclassified')
        (out / 'rejection-private.json').write_text(json.dumps(all_rej, ensure_ascii=False, indent=2))

        protocol = {
            'mfa_binary_sha256': EXPECTED['mfa_bin'],
            'mfa_dict_sha256': EXPECTED['dict'],
            'mfa_model_sha256': EXPECTED['model'],
            'mfa_config': cfg.read_text() if cfg is not None else 'n/a',
            'mfa_command': ' '.join(cmd) if cmd is not None else 'n/a',
            'mfa_exit_code': p.returncode if p is not None else -1,
            'mfa_stderr_tail': p.stderr[-1000:] if p is not None else 'n/a',
            'corpus_utt': len(utt) if utt is not None else 0,
            'corpus_speakers': len(spk_of) if spk_of is not None else 0,
            'eligible_scanned': len(dedup_indices),
            'aligned': len(rows_out),
            'eligible_rejections': rej_elig,
            'audio_rejections': rej_audio,
            'dedup_rejections': rej_dedup,
            'parse_rejections': rej_parse,
            'tokenization': 'pypinyin TONE3 neutral_tone_with_five tone_sandhi on r.old.characters (no punctuation); no dev/final selection',
            'duration_mapping': 'frame=clamp(ceil((t-first_frame)/frame_step),0,n); internal boundaries at neighbor midpoint; head/tail pinned; zero/overlap rejects',
            'center_scale': 'preserved from parent cache (float32)',
            'parent_cache_sha256': EXPECTED['parent'],
            'manifest_sha256': EXPECTED['manifest'],
            'targets_sha256': EXPECTED['targets'],
            'parent_rows_evidence_sha256': parent_row_hash_val,
            'original_vocab_size': len(parent_vocab),
            'new_vocab_size': len(vocab),
            'appended_token_count': len(new_tokens),
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'total_rows': total,
            'parent_rows': len(parent_rows),
            'extra_rows': len(rows_out),
            'control_sha256': control_sha,
            'expanded_sha256': expanded_sha,
        }
        (out / 'alignment-protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2))

        elapsed = time.monotonic() - start
        summary = {
            'status': status, 'actual_seconds': elapsed,
            'total_rows': total, 'parent_rows': len(parent_rows), 'extra_rows': len(rows_out),
            'vocab_size': len(vocab), 'original_vocab_size': len(parent_vocab),
            'appended_token_count': len(new_tokens),
            'control_sha256': control_sha, 'expanded_sha256': expanded_sha,
            'parent_rows_evidence_sha256': parent_row_hash_val,
        }
        (out / 'exit.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        (out / 'receipt.json').write_text(json.dumps(summary | {'out': str(out)}, ensure_ascii=False, indent=2))
        log('SUMMARY ' + json.dumps(summary, ensure_ascii=False))
        if status == 'refused_under_target':
            raise RuntimeError(f'total {total} < {TARGET_TOTAL_MIN}')
    except Exception as e:
        elapsed = time.monotonic() - start
        err = {'status': 'failed', 'actual_seconds': elapsed, 'error': str(e)[:500]}
        log('FAILED ' + str(e))
        log(traceback.format_exc())
        (out / 'exit.json').write_text(json.dumps(err, ensure_ascii=False, indent=2))
        (out / 'receipt.json').write_text(json.dumps(err | {'out': str(out)}, ensure_ascii=False, indent=2))
        raise
    log('done')


if __name__ == '__main__':
    main()
