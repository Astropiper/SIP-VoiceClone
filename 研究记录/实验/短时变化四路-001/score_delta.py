"""Score a published delta checkpoint using the unchanged frozen nine-case metrics."""

import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# This independent entry point must not leave bytecode in the frozen source trees.
sys.dont_write_bytecode = True

import numpy as np
import torch

import evaluate_more as frozen

c = frozen.c
require = frozen.require
sha = frozen.sha
PARENT_ROLE = 'frozen_24000'
CANDIDATE_ROLE = 'arm-candidate'
ROLES = (PARENT_ROLE, CANDIDATE_ROLE)
PARENT_UPDATE = 24000  # frozen baseline global step (experiment/层与还原对照-001 wide/last.pt)
INIT_SHA = '1472d4c23ae6a76fdf9901aaea5d6608fdf6870cadf0af9a090698d3383821b6'
INIT_GLOBAL_UPDATE = 104000
DELTA_STEPS = (4000, 8000)
DELTA_SEEDS = (24301, 24302)
DELTA_WEIGHTS = (0.0, 0.1, 0.3, 1.0)
CONFIG = {'acoustic_dim': 768, 'width': 256, 'layers': 4}
QUIET_DBFS = -45.0
QUIET_MIN_FRAMES = 3
QUIET_MAX_LEAK_DB = 6.0
GATE = {
    'planned_steps': [4000, 8000, 12000], 'adjacent_nodes_required': 2,
    'both_seeds_required': [24001, 24002], 'min_improvement': .05,
    'min_improved_scenes': 3, 'asr_total_edits_nonincrease': True,
    'speaker_median_nondecrease': True,
    'quiet': 'absolute original <= -45 dBFS with >=3 frames; no newly failing clip (>+6 dB) in any scene; relative-only quiet is descriptive',
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help='named formal .pt with its published sibling .json receipt')
    parser.add_argument('--protocol', type=Path, required=True, help='frozen evaluator protocol.json')
    parser.add_argument('--protocol-sha256', required=True, help='digest published as PROTOCOL_FROZEN')
    parser.add_argument('--out', type=Path, required=True, help='new, independent output directory')
    return parser.parse_args()


def load_protocol(path, digest):
    raw = path.read_bytes()
    require(c.SHA256.fullmatch(digest) and c.sha256_bytes(raw) == digest, 'frozen protocol digest mismatch')
    protocol = json.loads(raw)
    pins = {
        'cases_sha256': frozen.CASES, 'parent_sha256': frozen.PARENT,
        'track_manifest_sha256': frozen.TRACKS, 'encoder_id': frozen.ENCODER,
        'vocos_sha256': frozen.VOCOS, 'device': 'CPU', 'threads': 2,
        'torch': str(torch.__version__), 'sample_rate': frozen.SR,
        'hop': frozen.HOP, 'lag': frozen.LAG, 'minimum_pairs': 8,
        'known_windows_s': {key: list(bounds) for key, bounds in frozen.KNOWN.items()},
        'candidate_gate': GATE,
    }
    require(all(protocol.get(key) == value for key, value in pins.items()), 'frozen protocol or CPU environment mismatch')
    require((c.QUIET_ABS_DBFS, c.QUIET_MAX_LEAK_DB, c.QUIET_FRAME, c.QUIET_HOP)
            == (QUIET_DBFS, QUIET_MAX_LEAK_DB, 480, 240), 'quiet API differs from the frozen gate')
    return protocol


def published_snapshot(path):
    names = {f'checkpoint-{step:05d}.pt': step for step in DELTA_STEPS}
    require(path.name in names and not path.is_symlink(), 'expected a named formal checkpoint, not an alias')
    path = path.resolve(strict=True)
    receipt_path = path.with_suffix('.json')
    require(path.is_file() and receipt_path.is_file() and not receipt_path.is_symlink(), 'missing published checkpoint/receipt')
    raw = receipt_path.read_bytes()
    receipt = json.loads(raw)
    step = names[path.name]
    require(receipt['checkpoint'] == path.name and receipt['mode'] == 'formal'
            and type(receipt['update']) is int and receipt['update'] == step
            and type(receipt['seed']) is int and receipt['seed'] in DELTA_SEEDS
            and receipt['format'] == 'third-step-delta-v1'
            and receipt['global_update'] == INIT_GLOBAL_UPDATE + step
            and type(receipt['delta_weight']) is float and receipt['delta_weight'] in DELTA_WEIGHTS
            and receipt['parent_update'] == INIT_GLOBAL_UPDATE and receipt['parent_sha256'] == INIT_SHA,
            'formal receipt does not match the named node/parent')
    require(c.SHA256.fullmatch(receipt['sha256']) and receipt['sha256'] != frozen.PARENT
            and type(receipt['bytes']) is int and receipt['bytes'] == path.stat().st_size
            and receipt['sha256'] == sha(path), 'checkpoint size/digest mismatch')
    return path, receipt, c.sha256_bytes(raw)


def load_decoder(tts, path, device, update, feature_id, receipt=None):
    checkpoint = tts['load_checkpoint'](path, 'train-mel')
    expected = {
        'update': update, 'feature_layer': 12, 'feature_id': feature_id,
        'encoder_sha256': frozen.ENCODER, 'model_config': CONFIG,
    }
    if receipt is not None:
        expected.update(parent_update=INIT_GLOBAL_UPDATE, parent_sha256=INIT_SHA,
                        seed=receipt['seed'], feature_dim=768)
        require(all(receipt.get(key) == value for key, value in expected.items()), 'receipt feature/configuration mismatch')
        expected.update(global_update=INIT_GLOBAL_UPDATE + update, delta_weight=receipt['delta_weight'],
                        format='third-step-delta-v1', mode='formal')
    require(all(checkpoint.get(key) == value for key, value in expected.items()), f'{path.name}: checkpoint metadata mismatch')
    del checkpoint
    net, identity = tts['_load_mel_decoder'](path, device)
    digest = frozen.PARENT if receipt is None else receipt['sha256']
    require(identity == frozen.ENCODER and sha(path) == digest, f'{path.name}: identity or digest changed during load')
    role, name = (PARENT_ROLE, 'wide') if receipt is None else (CANDIDATE_ROLE, 'candidate')
    return {'key': role, 'name': name, 'label': f'{role} update {update}', 'update': update, 'net': net}


def render_and_measure(row, audio_dir, hub, voc, entries, tts, old, mask, bands, old_audio_dir):
    # Capture the exact inputs to the vocoder without a second encoder/decoder pass.
    mels = {}

    def capture(vocoder, mel, output):
        mels[output] = mel[0]
        return tts['_vocode'](vocoder, mel, output)

    rendered = c.render_case(row, audio_dir, hub, voc, entries, {**tts, '_vocode': capture})
    tracks = rendered['tracks']
    require(tracks['original']['sha256'] == mask['original_sha256'], f"{row['id']}: frozen mask source changed")
    waves = {role: frozen.wave(track, audio_dir) for role, track in tracks.items()}
    require(len({wave.shape for wave in waves.values()}) == 1, f"{row['id']}: unaligned tracks")
    for role, old_role in (('original', 'original'), ('reference', 'reference'), (PARENT_ROLE, 'arm-wide')):
        old_wave = frozen.wave(old['tracks'][old_role], old_audio_dir)
        require(old_wave.shape == waves[role].shape, f"{row['id']}.{role}: historical render length mismatch")
        gap = np.abs(old_wave - waves[role])
        require(gap.mean() < 1e-4 and gap.max() < 3e-3, f"{row['id']}.{role}: historical render mismatch")
    require(abs(tracks[PARENT_ROLE]['mel_l1'] - old['tracks']['arm-wide']['mel_l1']) < 1e-6,
            f"{row['id']}: parent Mel L1 does not reproduce")

    powers = {role: frozen.power(voc.feature_extractor, wave) for role, wave in waves.items()}
    mel_powers = {role: np.exp(2 * mels[Path(tracks[role]['path'])].double().numpy())
                  for role in ('reference', *ROLES)}
    shape = powers['original'].shape
    require(all(power.shape == shape and np.isfinite(power).all()
                for power in (*powers.values(), *mel_powers.values())), f"{row['id']}: invalid or unaligned spectrum")
    regions = {}
    for region, frames in mask['frames'].items():
        require(isinstance(frames, list) and all(type(i) is int and 0 <= i < shape[0] for i in frames)
                and sorted(set(frames)) == frames, f"{row['id']}.{region}: invalid frozen indices")
        if region != 'quiet':  # Pause leakage uses the separate, frozen raw PCM gate.
            regions[region] = {
                'frames': len(frames),
                'pre': {role: frozen.measure(mel_powers[role], mel_powers['reference'], frames, bands) for role in ROLES},
                'post': {role: frozen.measure(powers[role], powers['reference'], frames, bands) for role in ROLES},
                'control_vs_original': frozen.measure(powers['reference'], powers['original'], frames, bands),
            }
    absolute_frames = int(np.count_nonzero(20 * np.log10(np.maximum(c.frame_rms(waves['original']), 1e-12)) <= QUIET_DBFS))
    return rendered, regions, absolute_frames


def quiet_result(scored, absolute_frames):
    quiet = scored['quiet']
    judgeable = absolute_frames >= QUIET_MIN_FRAMES
    require((quiet['mode'] == 'absolute<=-45dbfs') == judgeable
            and (not judgeable or quiet['quiet_frames'] == absolute_frames)
            and quiet['max_leak_db'] == QUIET_MAX_LEAK_DB, f"{scored['id']}: quiet scoring differs from the frozen gate")
    leaks = {role: scored['tracks'][role]['quiet']['leak_db'] for role in ROLES}
    if judgeable:
        require(all(math.isfinite(leak) for leak in leaks.values()), f"{scored['id']}: missing judgeable quiet leakage")
    failed = {role: (leak > QUIET_MAX_LEAK_DB if judgeable else None) for role, leak in leaks.items()}
    return {**quiet, 'absolute_frames': absolute_frames, 'judgeable': judgeable,
            'judgeable_frames': absolute_frames if judgeable else 0, 'leak_db': leaks, 'failed': failed,
            'new_failure': (failed[CANDIDATE_ROLE] and not failed[PARENT_ROLE]) if judgeable else None}


def summarize(cases):
    per_role = {}
    for role in ROLES:
        values = [case['spectral']['middle']['post'][role]['signed_change_mae_db'] for case in cases]
        transcripts = [case['scores']['tracks'][role]['transcript'] for case in cases]
        speakers = [case['scores']['tracks'][role]['speaker_cosine'] for case in cases]
        asr_ok = [tr for tr in transcripts if tr['error'] is None and tr['text'] is not None
                  and tr['reference_chars'] > 0 and tr['edit_distance'] is not None]
        speaker_ok = [score for score in speakers if score is not None and math.isfinite(score)]
        finite_values = [value for value in values if value is not None and math.isfinite(value)]
        per_role[role] = {
            'primary_clips': len(finite_values),
            'clip_median_db': statistics.median(values) if cases and len(finite_values) == len(cases) else None,
            'asr_clips': len(asr_ok),
            'asr_totals': ({key: sum(tr[key] for tr in asr_ok) for key in
                            ('reference_chars', 'substitutions', 'deletions', 'insertions', 'edit_distance')}
                           if cases and len(asr_ok) == len(cases) else None),
            'speaker_clips': len(speaker_ok),
            'speaker_median': statistics.median(speaker_ok) if cases and len(speaker_ok) == len(cases) else None,
            'quiet_failed_clips': [case['id'] for case in cases if case['quiet']['failed'][role]],
        }
    return {'clips': len(cases), 'tracks': per_role, 'quiet': {
        'judgeable_frames': sum(case['quiet']['judgeable_frames'] for case in cases),
        'judgeable_clips': [case['id'] for case in cases if case['quiet']['judgeable']],
        'relative_only_clips': [case['id'] for case in cases if not case['quiet']['judgeable']],
        'new_failure_clips': [case['id'] for case in cases if case['quiet']['new_failure']],
        'new_failure': any(case['quiet']['new_failure'] for case in cases),
    }}


def report(cases, protocol):
    by_scene = defaultdict(list)
    for case in cases:
        by_scene[case['source']].append(case)
    scenes = {source: summarize(group) for source, group in by_scene.items()}
    overall = summarize(cases)
    paired_scenes = []
    for source, scene in scenes.items():
        p, q = (scene['tracks'][role]['clip_median_db'] for role in ROLES)
        scene['improved'] = q < p if p is not None and q is not None else None
        scene['candidate_minus_parent_db'] = q - p if scene['improved'] is not None else None
        if scene['improved'] is not None:
            paired_scenes.append(source)
    complete = len(cases) == 9 and len(paired_scenes) == len(scenes) == 4
    primary = {role: (statistics.median(scene['tracks'][role]['clip_median_db'] for scene in scenes.values())
                      if complete else None) for role in ROLES}
    parent, candidate = (overall['tracks'][role] for role in ROLES)
    p, q = (primary[role] for role in ROLES)
    improvement = (p - q) / p if complete and p > 0 else None
    improved = [source for source in paired_scenes if scenes[source]['improved']]
    gate = protocol['candidate_gate']
    primary_pass = (improvement >= gate['min_improvement'] and len(improved) >= gate['min_improved_scenes']
                    if improvement is not None else None)
    asr_pass = (candidate['asr_totals']['edit_distance'] <= parent['asr_totals']['edit_distance']
                if parent['asr_totals'] is not None and candidate['asr_totals'] is not None else None)
    speaker_pass = (candidate['speaker_median'] >= parent['speaker_median']
                    if parent['speaker_median'] is not None and candidate['speaker_median'] is not None else None)
    quiet_pass = not overall['quiet']['new_failure'] if overall['quiet']['judgeable_clips'] else None
    gates = {'primary_5pct_and_3of4': primary_pass, 'asr_nonincrease': asr_pass,
             'speaker_nondecrease': speaker_pass, 'no_new_quiet_failure': quiet_pass}
    status = ('insufficient' if None in gates.values() else
              'candidate_pending_listening' if all(gates.values()) else 'not_met')

    def example(field, highest=True):
        items = [(value, case) for case in cases if (value := field(case)) is not None and math.isfinite(value)]
        if not items:
            return None
        value, case = (max if highest else min)(items, key=lambda item: item[0])
        return {'id': case['id'], 'source': case['source'], 'value': value}

    worst = {
        'candidate_primary_db': example(lambda case: case['primary_db'][CANDIDATE_ROLE]),
        'largest_candidate_minus_parent_db': example(lambda case: case['candidate_minus_parent_db']),
        'smallest_candidate_minus_parent_db': example(lambda case: case['candidate_minus_parent_db'], highest=False),
        'candidate_asr_edits': example(lambda case: (
            case['scores']['tracks'][CANDIDATE_ROLE]['transcript']['edit_distance']
            if case['scores']['tracks'][CANDIDATE_ROLE]['transcript']['error'] is None else None)),
        'lowest_candidate_speaker_cosine': example(lambda case: case['scores']['tracks'][CANDIDATE_ROLE]['speaker_cosine'], highest=False),
        'candidate_judgeable_quiet_leak_db': example(lambda case: (
            case['quiet']['leak_db'][CANDIDATE_ROLE] if case['quiet']['judgeable'] else None)),
    }
    return {'status': status, 'gates': gates, 'single_checkpoint_pass': status == 'candidate_pending_listening',
            'primary_db': primary, 'primary_complete': complete, 'relative_improvement': improvement,
            'paired_scenes': paired_scenes, 'improved_scenes': improved, 'worst_examples': worst,
            'overall': overall, 'scenes': scenes, 'cases': cases}


def main():
    args = parse_args()
    os.umask(0o077)
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE'):
        require(os.environ.setdefault(key, '1') == '1', 'offline only')
    require(not torch.cuda.is_available() and torch.version.cuda is None, 'CPU-only PyTorch required')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    protocol_path = args.protocol.resolve(strict=True)
    protocol = load_protocol(protocol_path, args.protocol_sha256)
    path, receipt, receipt_sha = published_snapshot(args.checkpoint)
    parent_path = frozen.BASE / 'runs/wide/last.pt'
    historical = frozen.BASE / 'evaluation'
    manifest = frozen.PRIOR / 'cases.jsonl'
    require(sha(parent_path) == frozen.PARENT, 'parent digest mismatch')
    rows, case_digest = c.load_cases(manifest, c.DEFAULT_DENY_SOURCES, c.DEFAULT_DENY_PATH_SUBSTRINGS, c.DEFAULT_DENY_BASENAMES)
    require(case_digest == frozen.CASES and len(rows) == 9 and len({row['source'] for row in rows}) == 4, 'unexpected development set')
    raw_tracks = (historical / 'tracks.json').read_bytes()
    require(c.sha256_bytes(raw_tracks) == frozen.TRACKS, 'historical track manifest digest mismatch')
    old = {row['id']: row for row in json.loads(raw_tracks)['cases']}
    masks = protocol['window_masks']
    require(set(masks) == {row['id'] for row in rows} == set(old), 'frozen mask or historical track coverage mismatch')
    for row in rows:
        k = row['id']
        regions = {'middle', 'transition_speech', 'last_speech', 'quiet'}
        if k.startswith('0002-'):
            regions.update(frozen.KNOWN)
        require(Path(row['audio']).parent == frozen.PRIOR / 'case-audio'
                and old[k]['source'] == masks[k]['source'] == row['source']
                and old[k]['audio_source_sha256'] == row['sha256']
                and masks[k]['original_sha256'] == old[k]['tracks']['original']['sha256']
                and set(masks[k]['frames']) == regions, f'{k}: frozen inputs mismatch')

    out = args.out.expanduser().resolve()
    out.mkdir(mode=0o700)  # Refuse existing output; nothing in the frozen run is written.
    audio_dir = out / 'audio'
    audio_dir.mkdir(mode=0o700)
    tts = c.load_tts(frozen.ROOT / '程序/SIP-VoiceClone')
    cache = Path(os.environ['HF_HUB_CACHE']) / 'models--charactr--vocos-mel-24khz'
    require((cache / 'refs/main').read_text().strip() == frozen.REV
            and all(sha(cache / 'snapshots' / frozen.REV / key) == digest for key, digest in frozen.VOCOS.items()), 'Vocos pin mismatch')
    voc = tts['load_vocos']()
    fb = voc.feature_extractor.mel_spec.mel_scale.fb
    centres = (fb.T @ torch.linspace(0, frozen.SR / 2, fb.shape[0]) / fb.sum(dim=0)).numpy()
    bands = (centres >= 300) & (centres < 8000)
    locked_centres = np.asarray(protocol['frequency_centres_hz'])
    require(locked_centres.shape == centres[bands].shape and locked_centres.size > 0
            and np.allclose(locked_centres, centres[bands], rtol=0, atol=1e-3), 'frozen frequency bands differ')

    cpu = torch.device('cpu')
    hub = frozen.LayerEncoder(tts['load_hubert'](frozen.ROOT / '模型/chinese-hubert-base-fce03754', cpu), 12)
    try:
        require(hub.dim == 768 and hub.content_id == frozen.ENCODER, 'HuBERT identity mismatch')
        feature_id = f'{hub.feature_id}:dim-{hub.dim}'
        entries = [load_decoder(tts, parent_path, cpu, PARENT_UPDATE, feature_id),
                   load_decoder(tts, path, cpu, receipt['update'], feature_id, receipt)]
        repo = c.find_repo(frozen.ROOT, None)
        models = frozen.ROOT / '模型'
        speaker_model, template = models / 'campplus', repo / '说话声纹.json'
        speaker, templates = c.load_speaker(repo, speaker_model, template)
        asr = c.VerifiedASR(repo=repo, model_dir=models / 'ASR-project-verified-001',
                            device='cpu', dtype='float32', batch_size=2, max_new_tokens=256, language='Chinese')
        asr.load()
        c.exclusive_write_json(out / 'protocol.json', {
            'frozen_protocol': {'path': str(protocol_path), 'sha256': args.protocol_sha256},
            'parent': {'path': str(parent_path), 'sha256': frozen.PARENT, 'update': PARENT_UPDATE},
            'candidate': {**receipt, 'path': str(path), 'receipt_sha256': receipt_sha},
            'torch': str(torch.__version__), 'threads': 2, 'device': 'CPU',
            'code_sha256': {p.name: sha(p) for p in (Path(__file__), Path(frozen.__file__), Path(c.__file__),
                                                    Path(c.__file__).with_name('asr.py'))},
            'asr': asr.verification, 'speaker': {'path': str(speaker_model), 'template': str(template),
                                                'template_sha256': sha(template),
                                                'model_sha256': sha(speaker_model / 'campplus_cn_common.bin'),
                                                'configuration_sha256': sha(speaker_model / 'configuration.json')},
        })
        cases = []
        for row in rows:
            k = row['id']
            rendered, regions, absolute = render_and_measure(row, audio_dir, hub, voc, entries, tts,
                                                             old[k], masks[k], bands, historical / 'audio')
            scored = c.score_case(row, rendered, speaker, templates, asr)
            primary = {role: regions['middle']['post'][role]['signed_change_mae_db'] for role in ROLES}
            p, q = (primary[role] for role in ROLES)
            cases.append({'id': k, 'source': row['source'], 'spectral': regions, 'scores': scored,
                          'tracks': rendered['tracks'], 'quiet': quiet_result(scored, absolute), 'primary_db': primary,
                          'candidate_minus_parent_db': q - p if p is not None and q is not None else None})
            print('SCORED', k, flush=True)
        result = {'seed': receipt['seed'], 'update': receipt['update'], 'candidate_sha256': receipt['sha256'],
                  'delta_weight': receipt['delta_weight'],
                  'parent_sha256': frozen.PARENT, 'frozen_protocol_sha256': args.protocol_sha256,
                  **report(cases, protocol)}
        c.atomic_write_json(out / 'result.json', result)
        print('SCORE', json.dumps({'status': result['status'], 'gates': result['gates'], 'result': str(out / 'result.json')}), flush=True)
    finally:
        hub.close()


if __name__ == '__main__':
    with torch.inference_mode():
        main()
