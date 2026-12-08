"""Score the frozen three-arm terminal checkpoint on the existing nine cases, CPU offline."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys

import common as e
import numpy as np
import soundfile as sf
import torch

SHORT = e.EXP / '短时变化四路-2QCPLV/measure_delta.py'
SCORER_PINS = {
    SHORT: '98a30b9bbfed618bb74637c3b9f68c7b492b19c53fccd933848afd7a99643fa1',
    e.PAIR / 'compare.py': '638df6efa911aa943899c787586be08428936db91f9caacf59b0db2f0f660f85',
}
for path, digest in SCORER_PINS.items():
    e.require(e.tp.sha256_file(path) == digest, f'Scoring code changed: {path.name}')
sys.path.insert(0, str(SHORT.parent))
from measure_delta import average, lag_metrics
import compare as c


def gate(result, scenes, clips, arm, baseline):
    base, candidate = [result[key]['lags']['1'] for key in (baseline, arm)]
    improvement = (base['relative_mae'] - candidate['relative_mae']) / base['relative_mae']
    detail = {key: group[arm]['lags']['1']['relative_mae'] - group[baseline]['lags']['1']['relative_mae']
              for key, group in scenes.items()}
    word_change = {key: group[arm]['edits'] - group[baseline]['edits'] for key, group in scenes.items()}
    new_pause = [row['case'] for row in clips if row['arms'][arm]['pause_failed'] is True
                 and row['arms'][baseline]['pause_failed'] is False]
    criteria = {'detail_improvement_ge_5pct': improvement >= .05,
                'at_least_three_scenes_improved': sum(x < 0 for x in detail.values()) >= 3,
                'amplitude_no_further_from_real': abs(1-candidate['amplitude_ratio']) <= abs(1-base['amplitude_ratio']),
                'word_edits_no_increase_each_scene': all(x <= 0 for x in word_change.values()),
                'no_new_pause_failures': not new_pause}
    return {'pass': all(criteria.values()), 'criteria': criteria, 'relative_improvement': improvement,
            'scene_error_change': detail, 'scene_edits_change': word_change, 'new_pause_failures': new_pause}


def by_arm(clips):
    return {arm: {'lags': average([row['arms'][arm]['lags'] for row in clips]),
                  'edits': sum(row['arms'][arm]['edits'] for row in clips),
                  'pause_failures': sum(row['arms'][arm]['pause_failed'] is True for row in clips),
                  'speaker_median': statistics.median(row['arms'][arm]['speaker'] for row in clips)}
            for arm in e.ARMS}


def load_models(path):
    e.require(path.name == 'checkpoint-02000.pt' and not path.is_symlink(), 'Only score the terminal named checkpoint')
    receipt = json.loads(path.with_suffix('.json').read_bytes())
    digest = e.tp.sha256_file(path)
    e.require(receipt['update'] == e.STEPS and receipt['sha256'] == digest and receipt['bytes'] == path.stat().st_size,
              'Checkpoint receipt does not match terminal file')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    e.require(payload['format'] == e.FORMAT and payload['update'] == e.STEPS and payload['config'] == e.CONFIG
              and set(payload['models']) == set(e.ARMS), 'Checkpoint content does not match frozen protocol')
    models = {arm: e.make_decoder().eval() for arm in e.ARMS}
    for arm, model in models.items():
        model.load_state_dict(payload['models'][arm], strict=True)
    return models, digest


def score(row, scene, index, models, hub, voc, tts, out, speaker, templates, asr):
    case = f'{index:04d}'
    encoder_wave, mel_wave = tts['load_clean_waveforms'](Path(row['audio']))
    device = torch.device('cpu')
    encoded, lengths = e.encode_layers(hub, {'waveforms': encoder_wave.unsqueeze(0),
                                            'lengths': torch.tensor([encoder_wave.numel()])}, device)
    target = voc.feature_extractor(mel_wave.unsqueeze(0)).transpose(1, 2).contiguous()
    frames = target.size(1)
    mel_lengths = torch.tensor([frames])
    tracks = {}

    def record(key, path, wave, samples):
        wave = c.fit_torch(wave, samples)
        e.require(bool(torch.isfinite(wave).all() and wave.abs().max() > 0), f'{case} {key} silent or invalid')
        sf.write(str(path), wave.numpy(), 24000, subtype='PCM_16')
        tracks[key] = {'path': str(path), 'sha256': e.tp.sha256_file(path)}

    reference_path = out / f'{case}-reference.wav'
    reference = tts['_vocode'](voc, target, reference_path)
    samples = reference.numel()
    e.require(samples > 0, 'Invalid reference')
    record('original', out / f'{case}-original.wav', mel_wave, samples)
    record('reference', reference_path, reference, samples)
    arms = {}
    for arm, model in models.items():
        mel = e.predict(model, arm, encoded, lengths, mel_lengths, frames, hub)
        p = out / f'{case}-{arm}.wav'
        wave = tts['_vocode'](voc, mel, p)
        e.require(wave.numel() == samples, f'{case}: mismatched render duration')
        record(arm, p, wave, samples)
        arms[arm] = {'lags': lag_metrics(mel[0], target[0]), 'mel_l1': float((mel-target).abs().mean())}
    scored = c.score_case({**row, 'id': case}, {'tracks': tracks}, speaker, templates, asr)
    judgeable = scored['quiet']['mode'] == 'absolute<=-45dbfs'
    refs = set()
    for arm in e.ARMS:
        s = scored['tracks'][arm]
        tr, leak = s['transcript'], s['quiet']['leak_db']
        e.require(tr['error'] is None and tr['text'] is not None and tr['reference_chars'] > 0
                  and math.isfinite(leak) and s['speaker_cosine'] is not None and math.isfinite(s['speaker_cosine']),
                  f'Incomplete scoring at {case} {arm}')
        refs.add(tr['reference_chars'])
        arms[arm].update(edits=tr['edit_distance'], leak_db=leak, pause_failed=leak > 6 if judgeable else None,
                         speaker=s['speaker_cosine'])
    e.require(len(refs) == 1, 'Word denominator differs across arms')
    return {'case': case, 'scene': scene, 'frames': frames, 'chars': refs.pop(), 'pause_judgeable': judgeable,
            'arms': arms}, {'case': case, 'tracks': tracks, 'scores': scored}


@torch.inference_mode()
def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    e.require(torch.version.cuda is None, 'Expected CPU-only scoring runtime')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    e.preflight()
    rows, case_sha = c.load_cases(e.DEV, c.DEFAULT_DENY_SOURCES, c.DEFAULT_DENY_PATH_SUBSTRINGS, c.DEFAULT_DENY_BASENAMES)
    e.require(case_sha == e.PINS[e.DEV] and (c.QUIET_ABS_DBFS, c.QUIET_MAX_LEAK_DB) == (-45, 6), 'Case/quiet policy differs')
    models, digest = load_models(args.checkpoint)
    args.out.mkdir(mode=0o700)
    audio = args.out / 'audio'
    audio.mkdir(mode=0o700)
    tts = c.load_tts(e.PROJECT)
    repo = c.find_repo(e.ROOT, None)
    asr = c.VerifiedASR(repo=repo, model_dir=e.ROOT/'模型/ASR-project-verified-001', device='cpu',
                        dtype='float32', batch_size=2, max_new_tokens=256, language='Chinese')
    asr.load()
    speaker, templates = c.load_speaker(repo, e.ROOT/'模型/campplus', repo/'说话声纹.json')
    voc = tts['load_vocos']()
    hub = e.make_hub(torch.device('cpu'))
    scene_ids = {name: f'S{i}' for i, name in enumerate(sorted({r['source'] for r in rows}), 1)}
    e.tp.atomic_json(args.out/'protocol.json', {'checkpoint': digest, 'case_manifest': case_sha,
                    'torch': str(torch.__version__), 'asr': asr.verification, 'scenes': scene_ids,
                    'code': {p.name: h for p,h in SCORER_PINS.items()}, 'model': e.CONFIG})
    numbers = []
    try:
        for index, row in enumerate(rows, 1):
            metrics, private = score(row, scene_ids[row['source']], index, models, hub, voc, tts, audio, speaker, templates, asr)
            e.tp.atomic_json(args.out/f'case-{index:04d}.json', private)
            numbers.append(metrics)
            print(f'SCORED {index:04d}', flush=True)
    finally:
        hub.close()
    total = by_arm(numbers)
    scenes = {scene: by_arm([r for r in numbers if r['scene'] == scene]) for scene in scene_ids.values()}
    for arm in e.ARMS:
        total[arm]['lags'] = average([group[arm]['lags'] for group in scenes.values()])
    comparisons = {f'{arm}_vs_{base}': gate(total, scenes, numbers, arm, base)
                   for arm, base in (('l6','l12'), ('both','l12'), ('both','l6'))}
    e.require(len(numbers) == 9 and sum(row['chars'] for row in numbers) == 148 and len(scenes) == 4,
              'Missing cases, reference characters, or scenes')
    e.require(e.tp.sha256_file(args.checkpoint) == digest, 'Checkpoint changed during scoring')
    summary = {'status': 'completed', 'checkpoint_sha256': digest, 'tracks': total, 'by_scene': scenes,
               'comparisons': comparisons, 'layer6_continue': comparisons['l6_vs_l12']['pass'],
               'combination_continue': comparisons['both_vs_l12']['pass'] and comparisons['both_vs_l6']['pass'],
               'clip_count': len(numbers), 'reference_chars': 148, 'quiet_judgeable': sum(row['pause_judgeable'] for row in numbers),
               'cases': numbers}
    e.tp.atomic_json(args.out/'summary.json', summary)
    print('SCORING COMPLETE', {key: v['pass'] for key,v in comparisons.items()}, flush=True)


if __name__ == '__main__':
    main()
