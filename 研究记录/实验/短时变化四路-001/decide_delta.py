"""Compare completed paired Delta runs without selecting on weighted total loss."""
import argparse
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

PARENT = '1472d4c23ae6a76fdf9901aaea5d6608fdf6870cadf0af9a090698d3383821b6'
PROTOCOL = 'ffe46e553fbbe5b6d42a995fc1a82fe9a91b2b80ee043df3844ed26e10967196'
DEV = '02f0fa2a31a03ba6f6314282a45508f4053234ecbf4835b9cdf78a2e57a46cc6'
SCORE_BASE = '71452b9b4bf664ca6d858bc7e9dab2be258d3a9737ae05fb6af1b5a2b3f76567'
LAG_BASE = '84089a276779c8b548e2569b6b4b03c822d33327dd7bcf284bc8666b6be4b08e'
FROZEN = 'frozen_24000'
ROLE = 'arm-candidate'
TOKENS = {'0': 0.0, '01': 0.1, '03': 0.3, '10': 1.0}
LAGS = ('1', '2', '4')
LAG_STATS = ('mae', 'reference_amplitude', 'relative_mae', 'amplitude_ratio')
SCORE_REFERENCE = '长跑续训-Kx7mQp/score-24102-72000/result.json'
LAG_REFERENCE = '短时起伏分档-3kw34r/result.json'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, digest=None):
    data = path.read_bytes()
    need(digest is None or hashlib.sha256(data).hexdigest() == digest, f'Digest mismatch: {path}')
    return json.loads(data)

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def lag_coverage(cases, lag):
    expected = {case['id'].split('-')[0]: case['source'] for case in cases}
    rows = lag['clips']
    need(len(rows) == len(expected) and {r['case']: r['source'] for r in rows} == expected,
         'Time-scale clip coverage differs from the frozen scoring set')
    sources = set(expected.values())
    need(set(lag['by_source']) == sources and sorted(lag['source_macro']) == list(LAGS),
         'Wrong time-scale source or lag coverage')
    for r in rows:
        need(r['common_start_pairs'] == r['frames'] - 4 > 0 and sorted(r['lags']) == list(LAGS),
             f"Wrong time-scale window: {r['case']}")
    for h in LAGS:
        for field in LAG_STATS:
            for s in sources:
                observed = lag['by_source'][s][h][field]
                expected_mean = mean(r['lags'][h][field] for r in rows if r['source'] == s)
                need(isclose(observed, expected_mean, rel_tol=1e-12), f'Wrong within-source time-scale mean: {s}/{h}/{field}')
            expected_macro = mean(lag['by_source'][s][h][field] for s in sources)
            need(isclose(lag['source_macro'][h][field], expected_macro, rel_tol=1e-12), f'Wrong time-scale macro: {h}/{field}')



def score_fields(score, lag):
    need(score['primary_complete'] is True and score['frozen_protocol_sha256'] == PROTOCOL,
         'Incomplete frozen score')
    cases = score['cases']
    ids = sorted(c['id'] for c in cases)
    scenes = score['scenes']
    need(len(set(ids)) == len(cases) == 9 and len(scenes) == 4, 'Wrong score coverage')
    lag_coverage(cases, lag)
    local, = (c for c in cases if c['id'].startswith('0002-'))
    track = score['overall']['tracks'][ROLE]
    need(track['asr_clips'] == track['speaker_clips'] == track['primary_clips'] == 9
         and track['asr_totals']['reference_chars'] == 148, 'Incomplete guardrail metrics')
    quiet = score['overall']['quiet']['judgeable_clips']
    need(bool(quiet) and set(track['quiet_failed_clips']) <= set(quiet) <= set(ids), 'Incomplete pause metrics')
    stats = lag['source_macro']
    need(lag['status'] == 'completed' and sorted(stats) == list(LAGS), 'Incomplete time-scale metrics')
    result = {'primary_db': score['primary_db'][ROLE], 'local_0002_db': local['primary_db'][ROLE],
              'frozen_primary_db': score['primary_db'][FROZEN], 'frozen_0002_db': local['primary_db'][FROZEN],
              'relative_mae': {k: stats[k]['relative_mae'] for k in LAGS},
              'amplitude_ratio': {k: stats[k]['amplitude_ratio'] for k in LAGS},
              'scenes': {s: v['tracks'][ROLE]['clip_median_db'] for s, v in scenes.items()},
              'asr_edits': track['asr_totals']['edit_distance'], 'speaker_median': track['speaker_median'],
              'quiet_judgeable': sorted(quiet), 'quiet_failed': sorted(track['quiet_failed_clips']),
              'worst_case': score['worst_examples']['candidate_primary_db'], 'cases': ids}
    need(all(isfinite(n) for n in [result['primary_db'], result['local_0002_db'], result['speaker_median'],
                                  *result['relative_mae'].values(), *result['amplitude_ratio'].values(),
                                  *result['scenes'].values()]), 'Non-finite metric')
    return result


def arm(root, seed, token, node):
    tag = f'{seed}-{token}-{node}'
    run = root / f'run-{tag}'
    w = TOKENS[token]
    ck = run / f'checkpoint-{node:05d}.pt'
    receipt = read(run / f'checkpoint-{node:05d}.json')
    protocol = read(run / 'protocol.json')
    wrapper = read(root / f'run-{tag}.container.json')
    for label in ('score', 'lag'):
        need(read(root / f'{label}-{tag}.exit.json')['exit_code'] == 0, f'{label} failed: {tag}')
    need(wrapper['ok'] and wrapper['removed'] and wrapper['inner']['status'] == 'completed'
         and wrapper['inner']['update'] == node and wrapper['inner']['exit_code'] == 0, f'Run failed: {tag}')
    score = read(root / f'score-{tag}/result.json')
    lag = read(root / f'lag-{tag}/result.json')
    need(sha(ck) == receipt['sha256'] == score['candidate_sha256'] == lag['checkpoint_sha256']
         and receipt['parent_sha256'] == protocol['parent_sha256'] == PARENT
         and lag['dev_manifest_sha256'] == DEV, f'Mixed checkpoints: {tag}')
    for obj in (receipt, score, lag):
        need((obj['seed'], obj['delta_weight'], obj['update']) == (seed, w, node), f'Mixed arms: {tag}')
    log_files = [run / 'metrics.jsonl']
    if node == 8000 and seed == 24301:
        earlier = root / f'run-{seed}-{token}-4000'
        need(protocol['resume_checkpoint'] is not None and
             protocol['resume_sha256'] == sha(earlier / 'checkpoint-04000.pt'), f'Wrong resume parent: {tag}')
        log_files.insert(0, earlier / 'metrics.jsonl')
    else:
        need(protocol['resume_checkpoint'] is None and protocol.get('resume_sha256') is None,
             f'Expected fresh initialization from +72k: {tag}')
    records = [json.loads(line) for log in log_files for line in log.read_text(encoding='utf-8').splitlines()]
    batches = [(r['update'], r['indices'], r['batch_digest'], r['lr']) for r in records if r.get('split') == 'train']
    need([b[0] for b in batches] == list(range(1, node+1)) and all(isfinite(b[3]) and b[3] > 0 for b in batches),
         f'Missing or invalid actual updates: {tag}')
    valid = {r['update']: r for r in records if r.get('split') == 'validation'}
    need(sorted(valid) == list(range(0, node+1, 1000)), f'Wrong validation coverage: {tag}')
    settings = protocol['settings'].copy()
    need(settings.pop('delta_weight') == w, f'Wrong applied weight: {tag}')
    info = score_fields(score, lag)
    info.update(weight=w, elapsed_seconds=wrapper['seconds'], gpu=wrapper['gpu_index'], sha256=receipt['sha256'],
                validation=[{'update': step, 'mel_loss': valid[step]['mel_loss'],
                             'delta_loss': valid[step]['delta_loss']} for step in sorted(valid)])
    need(all(isfinite(v['mel_loss']) and isfinite(v['delta_loss']) for v in info['validation']), 'Non-finite validation')
    common = (settings, protocol['runtime'], protocol['initial_model_sha256'], batches,
              info['validation'][0], info['cases'], info['quiet_judgeable'], sorted(info['scenes']))
    return info, common


def pair(candidate, control, parent):
    up = sum(candidate['scenes'][s] < control['scenes'][s] for s in control['scenes'])
    mae = candidate['relative_mae']
    return {'no_slower_lag_regression': all(mae[h] <= control['relative_mae'][h] for h in LAGS),
            'fast_relative_gain_5pct_and_better_than_parent': mae['1'] <= .95 * control['relative_mae']['1']
            and mae['1'] < parent['relative_mae']['1'],
            'primary_and_3_of_4_scenes': candidate['primary_db'] < control['primary_db'] and up >= 3,
            'local_0002_better': candidate['local_0002_db'] < control['local_0002_db'],
            'validation_mel_no_worse': candidate['validation'][-1]['mel_loss'] <= control['validation'][-1]['mel_loss'],
            'matched_word_speaker_pause_no_worse': candidate['asr_edits'] <= control['asr_edits']
            and candidate['speaker_median'] >= control['speaker_median']
            and set(candidate['quiet_failed']) <= set(control['quiet_failed'])}


def absolute(candidate, parent):
    return {'nine_lt_3_8305': candidate['primary_db'] < 3.8305, 'local_lt_3_699': candidate['local_0002_db'] < 3.699,
            'fast_relative_lt_66_3pct': candidate['relative_mae']['1'] < .663,
            'asr_no_more_than_frozen_and_parent': candidate['asr_edits'] <= min(4, parent['asr_edits']),
            'speaker_ge_parent': candidate['speaker_median'] >= parent['speaker_median'],
            'no_quiet_failures': not candidate['quiet_failed']}


def load_parent(baseline_score, baseline_lag):
    score = read(baseline_score, SCORE_BASE)
    need(score['candidate_sha256'] == PARENT, 'Wrong +72k reference')
    return score_fields(score, read(baseline_lag, LAG_BASE))


def accepted(root, stage, parent, receipt_path):
    previous_stage = {'extend': 'screen', 'repeat': 'extend'}[stage]
    previous = decide(root, previous_stage, parent)
    need(previous['action'] == stage and read(receipt_path) == previous,
         'Previous decision does not match this run’s verified artifacts or gate')
    return previous


def decide(root, stage, parent):
    seed, node, tokens, selected = 24301, 4000, tuple(TOKENS), None
    if stage != 'screen':
        prev = accepted(root, stage, parent, root / ('decision-4000.json' if stage == 'extend' else 'decision-8000.json'))
        selected = next(k for k in TOKENS if k != '0' and TOKENS[k] == prev['selected_weight'])
        seed, node, tokens = (24302 if stage == 'repeat' else 24301), 8000, ('0', selected)
    data = {k: arm(root, seed, k, node) for k in tokens}
    control, common = data['0']
    need(all(v == common for _, v in data.values()), 'Settings or actual input-batch/LR sequences differed')
    cohort = {k: a for k, (a, _) in data.items()}
    for k, a in cohort.items():
        need(all(a[field] == parent[field] for field in ('cases', 'quiet_judgeable', 'frozen_primary_db', 'frozen_0002_db')),
             f'Frozen evaluation changed: {k}')
    checks = {k: pair(a, control, parent) for k, a in cohort.items() if k != '0'}
    targets = {k: absolute(a, parent) for k, a in cohort.items() if k != '0'}
    action = 'stop'
    if stage == 'screen':
        passing = [k for k, checks_k in checks.items() if all(checks_k.values())]
        if passing:
            selected = min(passing, key=lambda k: (cohort[k]['relative_mae']['1'], cohort[k]['primary_db'], TOKENS[k]))
            action = 'extend'
    elif all(checks[selected].values()) and all(targets[selected].values()):
        action = 'repeat' if stage == 'extend' else 'prepare-listening'
    return {'action': action, 'selected_weight': TOKENS[selected] if selected is not None else None,
            'seed': seed, 'node': node, 'parent': parent, 'arms': cohort, 'matched_updates': node,
            'paired_checks': checks, 'absolute_candidate_checks': targets}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--baseline-score', type=Path, required=True)
    p.add_argument('--baseline-lag', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stage', choices=('screen', 'extend', 'repeat'), required=True)
    args = p.parse_args()
    root = args.root.resolve(strict=True)
    parent = load_parent(args.baseline_score, args.baseline_lag)
    result = decide(root, args.stage, parent)
    with args.out.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write('\n')
    print(json.dumps({k: result[k] for k in ('action', 'selected_weight', 'paired_checks')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
