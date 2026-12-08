#!/usr/bin/env python3
"""Read-only distribution audit for the stage-three long-training follow-up.

Uses the frozen manifests, cache catalogs and Mel tensors from the previous
experiment. Writes audit.json, audit.md and, when triggers fire, a sampler plan
under the new experiment's distribution/ directory.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path('/data/wsl/语音信息合成')
OLD = ROOT / '实验/第三步扩量长训-T29-001'
NEW = ROOT / '实验/第三步后续长训-T31-001'
BINS = ((1.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 13.0))
BAND_EDGES = ((0, 2000), (2000, 4000), (4000, 8000), (8000, 12001))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def key(row):
    return hashlib.sha256(str(Path(row['audio']).resolve()).encode()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def bin_index(duration):
    for i, (lo, hi) in enumerate(BINS):
        if lo <= duration < hi:
            return i
    return len(BINS) - 1


def gini(values):
    x = np.sort(np.asarray(values, dtype=np.float64))
    if not len(x) or x.sum() <= 0:
        return float('nan')
    n = len(x)
    return float((n + 1 - 2 * np.sum(np.cumsum(x)) / x.sum()) / n)


def split_summary(records, frames, sessions):
    total_frames = int(sum(frames))
    total_hours = sum(r['duration_s'] for r in records) / 3600
    bin_frames = [int(sum(f for f, r in zip(frames, records) if bin_index(r['duration_s']) == b)) for b in range(len(BINS))]
    source_frames = collections.Counter()
    for r, f in zip(records, frames):
        source_frames[r['source']] += int(f)
    ranked = sorted(source_frames.values(), reverse=True)
    source_hours = collections.Counter()
    for r in records:
        source_hours[r['source']] += r['duration_s']
    month = collections.Counter()
    for r in records:
        match = re.match(r'(\d{4})年(\d{2})月', r['source'])
        if match:
            month[f'{match.group(1)}-{match.group(2)}'] += r['duration_s']
    return {
        'clips': len(records),
        'hours': total_hours,
        'sources': len(sessions),
        'frames': total_frames,
        'duration_bins': [{'lo': lo, 'hi': hi, 'clips': sum(1 for r in records if bin_index(r['duration_s']) == b),
                           'clip_share': sum(1 for r in records if bin_index(r['duration_s']) == b) / len(records),
                           'frames': bin_frames[b], 'frame_share': bin_frames[b] / total_frames}
                          for b, (lo, hi) in enumerate(BINS)],
        'max_session_frame_share': ranked[0] / total_frames if ranked else None,
        'top5_session_frame_share': sum(ranked[:5]) / total_frames if ranked else None,
        'top10_session_frame_share': sum(ranked[:10]) / total_frames if ranked else None,
        'session_frame_gini': gini(list(source_frames.values())),
        'max_session_hours': max(source_hours.values()) / 3600 if source_hours else None,
        'months': {k: v / 3600 for k, v in sorted(month.items())},
    }


def text_summary(records):
    chars = [len(r.get('text') or '') for r in records]
    text_rows = [r for r in records if r.get('text')]
    rates = [len(r['text']) / r['duration_s'] for r in text_rows if r['duration_s'] > 0]
    return {'rows_with_text': len(text_rows), 'characters': int(sum(chars)),
            'chars_per_second_median': float(np.median(rates)) if rates else None}


def load_catalog():
    catalog = {}
    for path in sorted((OLD / 'cache').glob('catalog-*.json')):
        for row in json.loads(path.read_text()):
            catalog[row['key']] = row
    return catalog


def sample_indices(records, limit, rng, per_session=2):
    # Stratify by session and duration bin, then fill with a shuffled remainder.
    groups = collections.defaultdict(list)
    for i, row in enumerate(records):
        groups[(row['source'], bin_index(row['duration_s']))].append(i)
    picked = []
    groups_list = list(groups.values())
    rng.shuffle(groups_list)
    for group in groups_list:
        picked.extend(group[:per_session])
    if len(picked) < limit:
        chosen = set(picked)
        remaining = [i for i in range(len(records)) if i not in chosen]
        rng.shuffle(remaining)
        picked.extend(remaining[:limit - len(picked)])
    picked = picked[:limit]
    return sorted(picked)


def band_stats(records, catalog, indices, extractor):
    fb = extractor.mel_spec.mel_scale.fb.detach().float()
    freqs = torch.linspace(0, 12000, fb.shape[0])
    centers = (fb * freqs[:, None]).sum(0) / fb.sum(0).clamp_min(1e-9)
    band_bins = [((centers >= lo) & (centers < hi)).nonzero().flatten().tolist() for lo, hi in BAND_EDGES]
    per_clip = []
    for i in indices:
        row = records[i]
        data = torch.load(OLD / 'cache' / (key(row) + '.pt'), map_location='cpu', weights_only=True)
        mel = data['mel'].float()
        linear = torch.exp(mel).clamp_min(1e-7)
        total = linear.sum(0)
        item = {'source': row['source'], 'duration_s': row['duration_s']}
        for (lo, hi), sel in zip(BAND_EDGES, band_bins):
            if sel:
                item[f'band_{lo}_{hi}_db'] = float(10 * torch.log10(linear[:, sel].mean().clamp_min(1e-7)))
                item[f'band_{lo}_{hi}_share'] = float((linear[:, sel].sum() / total.sum()).mean())
        if 'band_0_2000_db' in item and 'band_4000_8000_db' in item:
            item['high_band_ratio_db'] = item['band_4000_8000_db'] - item['band_0_2000_db']
            item['high_band_outlier'] = item['high_band_ratio_db'] > 3.0
        per_clip.append(item)
    return per_clip


def summarize_bands(per_clip):
    out = {'clips': len(per_clip)}
    for band in ('0_2000', '2000_4000', '4000_8000', '8000_12001'):
        values = [x[f'band_{band}_db'] for x in per_clip if f'band_{band}_db' in x]
        shares = [x[f'band_{band}_share'] for x in per_clip if f'band_{band}_share' in x]
        out[f'band_{band}'] = {
            'db_median': float(np.median(values)) if values else None,
            'db_p10': float(np.percentile(values, 10)) if values else None,
            'db_p90': float(np.percentile(values, 90)) if values else None,
            'share_median': float(np.median(shares)) if shares else None,
        }
    outliers = [x['high_band_ratio_db'] for x in per_clip if 'high_band_ratio_db' in x]
    out['high_band_outlier_rate'] = sum(1 for x in per_clip if x.get('high_band_outlier')) / len(per_clip) if per_clip else None
    out['high_band_ratio_db_median'] = float(np.median(outliers)) if outliers else None
    by_session = collections.defaultdict(list)
    for x in per_clip:
        if 'band_2000_4000_db' in x:
            by_session[x['source']].append(x['band_2000_4000_db'])
    out['session_2_4k_db_median'] = {s: float(np.median(v)) for s, v in by_session.items() if len(v) >= 3}
    return out


def pause_stats(records, indices, spec, load_waveforms):
    per_clip = []
    for i in indices:
        row = records[i]
        _, wave = load_waveforms(row['audio'])
        audio = wave.numpy()
        rms = spec.rms_frames(audio)
        db = 20 * np.log10(np.maximum(rms, 1e-20))
        pause = spec.runs(db <= -45, 5)
        active = spec.active_mask(audio)
        per_clip.append({'source': row['source'], 'duration_s': row['duration_s'],
                         'pause_frame_share': float(pause.mean()) if len(pause) else None,
                         'active_frame_share': float(active.mean()) if len(active) else None})
    return per_clip


def summarize_pause(per_clip):
    values = [x['pause_frame_share'] for x in per_clip if x['pause_frame_share'] is not None]
    by_session = collections.defaultdict(list)
    for x in per_clip:
        if x['pause_frame_share'] is not None:
            by_session[x['source']].append(x['pause_frame_share'])
    return {'clips': len(values), 'pause_frame_share_median': float(np.median(values)) if values else None,
            'pause_frame_share_p10': float(np.percentile(values, 10)) if values else None,
            'pause_frame_share_p90': float(np.percentile(values, 90)) if values else None,
            'session_median': {s: float(np.median(v)) for s, v in by_session.items()}}


def error_summary(records, catalog, score_path):
    if not score_path.exists():
        return None
    scores = {row['key']: row for row in json.loads(score_path.read_text())}
    joined = []
    for row in records:
        score = scores.get(key(row))
        if score:
            joined.append((row, score))
    if not joined:
        return None
    bins = []
    for b, (lo, hi) in enumerate(BINS):
        part = [(r, s) for r, s in joined if lo <= r['duration_s'] < hi]
        frames = sum(s['mel_frames'] for _, s in part)
        bins.append({'lo': lo, 'hi': hi, 'clips': len(part),
                     'frame_weighted_mel_l1': sum(s['mel_l1'] * s['mel_frames'] for _, s in part) / frames if frames else None,
                     'median_mel_l1': float(np.median([s['mel_l1'] for _, s in part])) if part else None})
    by_session = collections.defaultdict(list)
    for r, s in joined:
        by_session[r['source']].append(s['mel_l1'])
    return {'clips': len(joined), 'duration_bins': bins,
            'session_median_mel_l1': {s: float(np.median(v)) for s, v in by_session.items()}}


def make_weights(records, catalog, natural_frame_share, triggers):
    durations = np.asarray([r['duration_s'] for r in records], dtype=np.float64)
    frames = np.asarray([catalog[key(r)]['mel_frames'] for r in records], dtype=np.int64)
    bins = np.asarray([bin_index(d) for d in durations], dtype=np.int64)
    n_bins = np.asarray([(bins == b).sum() for b in range(len(BINS))], dtype=np.float64)
    target = np.asarray([0.12, 0.18, 0.25, 0.45], dtype=np.float64) if triggers['duration'] else np.asarray(natural_frame_share, dtype=np.float64)
    weights = np.zeros(len(records), dtype=np.float64)
    for b in range(len(BINS)):
        if n_bins[b] == 0:
            continue
        sel = bins == b
        weights[sel] = target[b] / (n_bins[b] * durations[sel])
    source_frames = collections.Counter()
    for r, f in zip(records, frames):
        source_frames[r['source']] += int(f)
    total_frames = sum(source_frames.values())
    for i, r in enumerate(records):
        share = source_frames[r['source']] / total_frames
        weights[i] *= min(1.0, 0.05 / max(share, 1e-12))
    weights /= np.median(weights)
    best = None
    for lo, hi in ((0.5, 2.0), (0.25, 4.0), (0.1, 10.0)):
        candidate = np.clip(weights, lo, hi)
        candidate /= candidate.sum()
        rng = np.random.default_rng(29)
        draws = rng.choice(len(records), size=200000, replace=True, p=candidate)
        realized = np.asarray([frames[draws][bins[draws] == b].sum() / frames[draws].sum() for b in range(len(BINS))])
        sess = collections.Counter()
        for i in draws:
            sess[records[int(i)]['source']] += int(frames[int(i)])
        ranked = sorted(sess.values(), reverse=True)
        deviation = float(np.max(np.abs(realized - target)))
        candidate_info = {'clip_cap': [lo, hi], 'realized_frame_share': realized.tolist(),
                          'max_abs_deviation': deviation,
                          'top1_session_frame_share': ranked[0] / sum(ranked),
                          'top10_session_frame_share': sum(ranked[:10]) / sum(ranked)}
        if best is None or candidate_info['max_abs_deviation'] < best[1]['max_abs_deviation']:
            best = (candidate, candidate_info)
        if deviation <= 0.02 and ranked[0] / sum(ranked) <= 0.10:
            break
    return best[0], best[1], target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--band-train', type=int, default=3000)
    parser.add_argument('--band-extra', type=int, default=1200)
    parser.add_argument('--pause-per-session', type=int, default=2)
    parser.add_argument('--seed', type=int, default=31)
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / '程序/SIP-VoiceClone'))
    sys.path.insert(0, str(NEW))
    from tts.mel import load_vocos
    from tts.data import load_clean_waveforms
    import spectral

    NEW.joinpath('distribution').mkdir(parents=True, exist_ok=True)
    train = rows(OLD / 'split/train.jsonl')
    extra = rows(OLD / 'expand-6000/extra-train.jsonl')
    expanded = rows(OLD / 'expand-6000/train-expanded.jsonl')
    valid = rows(OLD / 'split/valid.jsonl')
    test = rows(OLD / 'split/test.jsonl')
    catalog = load_catalog()
    for name, data in [('train', train), ('extra', extra), ('expanded', expanded), ('valid', valid), ('test', test)]:
        missing = [r for r in data if key(r) not in catalog]
        if missing:
            raise ValueError(f'{name}: {len(missing)} clips missing from cache catalog')

    def frames(data):
        return [catalog[key(r)]['mel_frames'] for r in data]

    rng = np.random.default_rng(args.seed)
    summary = {
        'train': split_summary(train, frames(train), {r['source'] for r in train}),
        'extra': split_summary(extra, frames(extra), {r['source'] for r in extra}),
        'expanded': split_summary(expanded, frames(expanded), {r['source'] for r in expanded}),
        'valid': split_summary(valid, frames(valid), {r['source'] for r in valid}),
        'test': split_summary(test, frames(test), {r['source'] for r in test}),
    }
    for name, data in [('train', train), ('extra', extra), ('expanded', expanded), ('valid', valid), ('test', test)]:
        summary[name]['text'] = text_summary(data)

    extractor = load_vocos().feature_extractor
    band_indices = {
        'train': sample_indices(train, args.band_train, rng),
        'extra': sample_indices(extra, args.band_extra, rng),
        'valid': list(range(len(valid))),
        'test': list(range(len(test))),
    }
    bands = {name: band_stats(data, catalog, band_indices[name], extractor)
             for name, data in [('train', train), ('extra', extra), ('valid', valid), ('test', test)]}
    band_summary = {name: summarize_bands(per_clip) for name, per_clip in bands.items()}

    pause_indices = {name: sample_indices(data, min(len(data), max(1, args.pause_per_session * len({r['source'] for r in data}))), rng, per_session=args.pause_per_session)
                     for name, data in [('train', train), ('extra', extra), ('valid', valid), ('test', test)]}
    pauses = {name: pause_stats(data, pause_indices[name], spectral, load_clean_waveforms)
              for name, data in [('train', train), ('extra', extra), ('valid', valid), ('test', test)]}
    pause_summary = {name: summarize_pause(per_clip) for name, per_clip in pauses.items()}

    errors = {
        'valid': error_summary(valid, catalog, OLD / 'score/fusion-expanded-valid/metrics.json'),
        'test': error_summary(test, catalog, OLD / 'score/fusion-expanded-test/metrics.json'),
    }

    train_natural = summary['train']['duration_bins']
    natural_frame_share = [b['frame_share'] for b in train_natural]
    train_2_4k = band_summary['train']['session_2_4k_db_median']
    test_2_4k = band_summary['test']['band_2000_4000']['db_median']
    mismatch = [s for s, v in train_2_4k.items() if test_2_4k is not None and v < test_2_4k - 1.0]
    valid_ratio = None
    if errors['valid']:
        one = errors['valid']['duration_bins'][0]['frame_weighted_mel_l1']
        eight = errors['valid']['duration_bins'][3]['frame_weighted_mel_l1']
        if one is not None and eight:
            valid_ratio = one / eight
    train_pause = pause_summary['train']['pause_frame_share_median']
    test_pause = pause_summary['test']['pause_frame_share_median']
    train_hb = band_summary['train']['high_band_outlier_rate']
    test_hb = band_summary['test']['high_band_outlier_rate']
    triggers = {
        'session': summary['train']['top10_session_frame_share'] > 0.50 or summary['train']['max_session_frame_share'] > 0.10,
        'duration': natural_frame_share[0] < 0.05 and valid_ratio is not None and valid_ratio > 1.2,
        'band': bool(train_2_4k) and len(mismatch) / len(train_2_4k) > 0.30,
        'pause': train_pause is not None and test_pause is not None and train_pause < 0.5 * test_pause,
        'high_band': train_hb is not None and test_hb is not None and train_hb > 3 * test_hb,
    }
    trigger_values = {
        'train_top10_session_frame_share': summary['train']['top10_session_frame_share'],
        'train_max_session_frame_share': summary['train']['max_session_frame_share'],
        'train_1_3_frame_share': natural_frame_share[0],
        'valid_1_3_vs_8_12_l1_ratio': valid_ratio,
        'train_2_4k_mismatch_session_share': len(mismatch) / len(train_2_4k) if train_2_4k else None,
        'train_pause_share': pause_summary['train']['pause_frame_share_median'],
        'test_pause_share': pause_summary['test']['pause_frame_share_median'],
        'train_high_band_outlier_rate': band_summary['train']['high_band_outlier_rate'],
        'test_high_band_outlier_rate': band_summary['test']['high_band_outlier_rate'],
    }

    plan = {'created': '2026-12-07', 'triggers': triggers, 'trigger_values': trigger_values,
            'natural_frame_share': natural_frame_share, 'run_balanced': bool(triggers['session'] or triggers['duration']),
            'target_frame_share': [0.12, 0.18, 0.25, 0.45] if (triggers['session'] or triggers['duration']) else natural_frame_share,
            'session_cap_share': 0.05,
            'band_mismatch_sessions': mismatch}
    if plan['run_balanced']:
        weights, realized, target = make_weights(train, catalog, natural_frame_share, triggers)
        plan['target_frame_share'] = target.tolist()
        plan['preflight'] = realized
        payload = {'manifest': str(OLD / 'split/train-expanded.jsonl'),
                   'manifest_sha256': sha(OLD / 'expand-6000/train-expanded.jsonl'),
                   'keys': [key(r) for r in expanded],
                   'weights': weights.tolist(),
                   'target_frame_share': target.tolist(),
                   'natural_frame_share': natural_frame_share,
                   'triggers': triggers}
        atomic_json(NEW / 'distribution/sampling-weights.json', payload)
        plan['weights_file'] = str(NEW / 'distribution/sampling-weights.json')
        plan['weights_sha256'] = sha(NEW / 'distribution/sampling-weights.json')

    audit = {'inputs': {'train': len(train), 'extra': len(extra), 'expanded': len(expanded),
                        'valid': len(valid), 'test': len(test),
                        'train_sha256': sha(OLD / 'split/train.jsonl'),
                        'expanded_sha256': sha(OLD / 'expand-6000/train-expanded.jsonl'),
                        'valid_sha256': sha(OLD / 'split/valid.jsonl'),
                        'test_sha256': sha(OLD / 'split/test.jsonl')},
             'catalog_clips': len(catalog),
             'summary': summary, 'bands': band_summary, 'band_samples': {k: len(v) for k, v in band_indices.items()},
             'pauses': pause_summary, 'errors': errors, 'triggers': triggers, 'trigger_values': trigger_values}
    atomic_json(NEW / 'distribution/audit.json', audit)
    atomic_json(NEW / 'distribution/plan.json', plan)
    atomic_json(NEW / 'distribution/exit.json', {'status': 'completed', 'catalog_clips': len(catalog),
                                                  'band_samples': {k: len(v) for k, v in band_indices.items()}})

    lines = ['# 第三步训练集分布审计', '', f"输入：train {len(train)}、extra {len(extra)}、valid {len(valid)}、test {len(test)}；缓存 {len(catalog)} 段。", '']
    lines.append('## 时长与场次')
    lines.append('| 集合 | 段数 | 小时 | 场次 | 1–3 帧占比 | 3–5 | 5–8 | 8–12 | 最大场次帧占比 | 前10场帧占比 | Gini |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name in ('train', 'extra', 'expanded', 'valid', 'test'):
        s = summary[name]
        shares = [b['frame_share'] for b in s['duration_bins']]
        lines.append(f"| {name} | {s['clips']} | {s['hours']:.4f} | {s['sources']} | {shares[0]:.1%} | {shares[1]:.1%} | {shares[2]:.1%} | {shares[3]:.1%} | {s['max_session_frame_share']:.1%} | {s['top10_session_frame_share']:.1%} | {s['session_frame_gini']:.3f} |")
    lines += ['', '## 频带与停顿（抽样）', '',
              '| 集合 | 2–4 kHz 中位 dB | 4–8 kHz 中位 dB | 4–8/0–2 中位 dB | 高频离群率 | 停顿帧占比中位 |',
              '|---|---:|---:|---:|---:|---:|']
    for name in ('train', 'extra', 'valid', 'test'):
        b = band_summary[name]
        p = pause_summary[name]
        lines.append(f"| {name} | {b['band_2000_4000']['db_median']:.2f} | {b['band_4000_8000']['db_median']:.2f} | {b['high_band_ratio_db_median']:.2f} | {b['high_band_outlier_rate']:.3%} | {p['pause_frame_share_median']:.3f} |")
    lines += ['', '## 验证误差（fusion-expanded 100k）', '',
              '| 时长档 | 段数 | 帧加权 Mel L1 | 中位 Mel L1 |', '|---|---:|---:|---:|']
    if errors['valid']:
        for b in errors['valid']['duration_bins']:
            lines.append(f"| {b['lo']:.0f}–{b['hi']:.0f}s | {b['clips']} | {b['frame_weighted_mel_l1']:.6f} | {b['median_mel_l1']:.6f} |")
    lines += ['', '## 触发条件', '', '| 条件 | 实测 | 是否触发 |', '|---|---:|---|']
    for name, value in triggers.items():
        lines.append(f'| {name} | {trigger_values.get({"session":"train_top10_session_frame_share","duration":"valid_1_3_vs_8_12_l1_ratio","band":"train_2_4k_mismatch_session_share","pause":"train_pause_share","high_band":"train_high_band_outlier_rate"}[name])} | {value} |')
    lines += ['', f"`run_balanced={plan['run_balanced']}`；目标帧占比 {plan['target_frame_share']}。", '']
    (NEW / 'distribution/audit.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'plan': plan, 'summary': {k: {kk: vv for kk, vv in v.items() if kk != 'months'} for k, v in summary.items()}}, ensure_ascii=False, indent=2)[:4000], flush=True)


if __name__ == '__main__':
    main()
