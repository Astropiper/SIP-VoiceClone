"""Independently verify runtime artifacts and export identity-free numeric evidence."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--crop-run', type=Path, required=True)
    parser.add_argument('--boundary-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    sys.path.insert(0, str(args.root / '实验/第二步文字接续-PoBen5'))
    import run_text as r
    import compare as c
    t = r.torch
    exp = args.root / '实验'
    ck_sha = '6e28569ccebe38bec07dcf19c82aa938bb904f9e252b933038cdef68659e45dd'
    r.require(r.tp.sha256_file(exp / '旧二扩量-14MK2H/snapshots/text-38400.pt') == ck_sha, 'Checkpoint changed')
    def read(path):
        return json.loads(path.read_bytes())
    crop = read(args.crop_run / 'summary.json')
    dep_dir = exp / '文字依赖追因-task22-001'
    dependence = read(dep_dir / 'summary.json')
    history_dir = exp / '训练历史追因-task22-001'
    history = read(history_dir / 'summary.json')
    boundary = read(args.boundary_run / 'summary.json')
    geometry_dir = exp / '文字路径追因-task22-001'
    geometry = read(geometry_dir / 'summary.json')
    coverage_dir = exp / '字词覆盖追因-task22-001'
    coverage = read(coverage_dir / 'coverage.json')
    receipts = {}
    for name, directory in [('crop', args.crop_run), ('dependence', dep_dir), ('history', history_dir),
                            ('boundary', args.boundary_run), ('geometry', geometry_dir), ('coverage', coverage_dir)]:
        receipt = read(directory / 'exit.json')
        r.require(receipt['status'] == 'completed' and receipt['checkpoint_updates'] == 0, f'{name} runtime incomplete')
        receipts[name] = receipt
    provenance = {'text': inspect.getfile(r.TextAcousticModel), 'run_text': inspect.getfile(r),
                  'compare': inspect.getfile(c), 'asr': inspect.getfile(c.VerifiedASR)}
    provenance = {name: {'path': path, 'sha256': r.tp.sha256_file(Path(path))} for name, path in provenance.items()}
    r.require(provenance['text']['sha256'] == read(geometry_dir / 'protocol.json')['text_source_sha256'], 'Actual imported text source differs from pinned source')
    verified_audio = 0
    plans = read(exp / '旧二换词-SeQPdc/protocol.json')['pairs']
    for name, directory, result in [('crop', args.crop_run, crop), ('dependence', dep_dir, dependence)]:
        raw = {item['id']: item['tracks'] for item in read(directory / 'transcripts-private.json')}
        for pair in result['pairs']:
            plan = next(plan for plan in plans if plan['id'] == pair['id'])
            for track, score in pair['score'].items():
                transcript = raw[pair['id']][track]
                r.require(transcript['error'] is None, 'Private transcript failed')
                normalized = c.normalize_text(transcript['text'])
                index = 1 if name == 'crop' and '_B' in track else 0
                wanted, other = (c.normalize_text(plan['words'][index]), c.normalize_text(plan['words'][1 - index]))
                r.require(score['target_present'] == (wanted in normalized) and score['other_present'] == (other in normalized), 'Target score differs')
                counts = c.edit_counts(c.normalize_text(plan['prompts'][index]), normalized)
                r.require(all(score[k] == v for k, v in counts.items()), 'Independent transcript score differs')
                audio_name = f'{pair["id"]}-' + ('real-control' if name == 'crop' else 'real') if track == 'real_control' else f'{pair["id"]}-' + ('prefix-only' if track == 'prefix_only' else track)
                path = directory / 'audio' / f'{audio_name}.wav'
                expected = pair['audio_sha256'][track] if name == 'crop' else pair['audio'][track]['sha256']
                r.require(r.tp.sha256_file(path) == expected, 'Rendered audio changed')
                info = r.sf.info(path)
                r.require(info.samplerate == 24000 and info.channels == 1, 'Audio contract changed')
                if track != 'prefix_only':
                    n = pair['feature_checks']['n'] if name == 'crop' else pair['frames']
                    seconds = (r.old.CONTRACT['receptive_field'] + (n - 1) * r.old.CONTRACT['stride']) / 16000
                    r.require(abs(info.duration - seconds) < .03, 'Diagnostic common duration changed')
                verified_audio += 1
    crop_public = []
    for pair in crop['pairs']:
        path = args.crop_run / 'tensors' / f'{pair["id"]}.pt'
        r.require(r.tp.sha256_file(path) == pair['tensor_sha256'], 'Crop tensors changed')
        data = t.load(path, map_location='cpu', weights_only=True)
        k = data['cropped'].shape[0]
        n = data['target'].shape[0]
        r.require(data['rollout'].shape == (2, n, 768), 'Rollout shape differs')
        r.require(t.equal(data['rollout'][0, :k], data['cropped']) and t.equal(data['rollout'][1, :k], data['cropped']), 'A/B prefixes differ')
        plan = next(item for item in plans if item['id'] == pair['id'])
        start, end = plan['seconds_intersection']
        times = data['frame_times']
        word = (times >= start) & (times < end)
        outside = (times < start - .12) | (times >= end + .12)
        r.require(int(word.sum()) == pair['feature_checks']['word_frames'] and int(outside.sum()) == pair['feature_checks']['outside_frames'], 'Statistic scope differs')
        sources = {
            'cropped_suffix_word_mae': data['rollout'],
            'full_encoded_prefix_word_mae': data['full_encoded_rollout'],
            'anchor_A_word_mae': data['shared_A'],
            'anchor_B_word_mae': data['shared_B'],
            'full_real_teacher_diagnostic_word_mae': t.stack((data['full_real_teacher_A_diagnostic'], data['full_real_teacher_B_diagnostic'])),
        }
        for name, values in sources.items():
            delta = (values[0] - values[1]).abs().mean(-1)
            wanted = float(delta[word].mean())
            other = float(delta[outside].mean())
            recorded = pair['feature_checks'][name]
            r.require(abs(recorded['word_mae'] - wanted) < 1e-7 and abs(recorded['outside_mae'] - other) < 1e-7, 'Feature statistic differs from tensors')
            r.require(abs(recorded['word_over_outside'] - wanted / max(other, 1e-12)) < 1e-5, 'Feature ratio differs')
        crop_public.append({'id': pair['id'], 'words': pair['words'], 'feature_checks': pair['feature_checks'],
                            'score': pair['score'], 'audio_sha256': pair['audio_sha256']})
    history_means = []
    for step in (1600, 6400, 22400, 38400):
        for kind in ('dev', 'train'):
            values = [row for row in history['rows'] if row['step'] == step and row['kind'] == kind]
            history_means.append({'step': step, 'kind': kind, 'samples': len(values),
                                  **{key: statistics.mean(row[key] for row in values) for key in
                                     ('correct_mae', 'shuffle_mae', 'no_text_mae', 'mean_memory_mae',
                                      'shuffle_prediction_delta', 'no_text_prediction_delta', 'mean_memory_prediction_delta', 'persistence_mae')}})
    public_dependence = [{key: value for key, value in pair.items() if key != 'audio'} for pair in dependence['pairs']]
    public_coverage = [{'recordings': manifest['recordings'], 'sha256': manifest['sha256'], 'pairs': manifest['pairs']} for manifest in coverage['manifests']]
    public = {'status': 'verified', 'checkpoint_sha256': ck_sha, 'checkpoint_updates': 0,
              'receipts': receipts, 'source_provenance': provenance, 'verified_audio_files': verified_audio,
              'crop': {'pairs': crop_public, 'counts': crop['counts']},
              'dependence': {'pairs': public_dependence, 'counts': dependence['counts'],
                             'horizon_four_scene_mean': {key: statistics.mean(pair['horizons'][key]['mae'] for pair in dependence['pairs']) for key in ('1', '2', '4', '8', '16', '32')}},
              'history': {'rows': history['rows'], 'means': history_means}, 'boundary': boundary,
              'geometry': geometry, 'coverage': public_coverage,
              'scope': 'machine transcription, fixed development cases, all real-information-assisted diagnostics; no training or human listening',
              'source_artifact_sha256': {str(path): r.tp.sha256_file(path) for path in
                                         (args.crop_run / 'summary.json', dep_dir / 'summary.json', history_dir / 'summary.json',
                                          args.boundary_run / 'summary.json', geometry_dir / 'summary.json', coverage_dir / 'coverage.json')}}
    r.tp.atomic_json(args.out / 'evidence.json', public)
    r.tp.atomic_json(args.out / 'exit.json', {'status': 'completed', 'checkpoint_updates': 0, 'verified_audio_files': verified_audio})
    print(f'VERIFIED {verified_audio} audio files; all crop prefixes/shapes, transcript scores, runtime receipts and checkpoint hashes', flush=True)


if __name__ == '__main__':
    main()
