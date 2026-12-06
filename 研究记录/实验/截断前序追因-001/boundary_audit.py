"""Inspect saved cropped rollout before/after frozen③; no training or waveform export."""
import argparse
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--crop-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    sys.path.insert(0, str(args.root / '实验/第二步文字接续-PoBen5'))
    import run_text as r
    t = r.torch
    r.require(t.version.cuda is None and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only required')
    t.set_num_threads(6)
    t.set_num_interop_threads(1)
    protocol = json.loads((args.crop_run / 'protocol.json').read_bytes())
    summary = json.loads((args.crop_run / 'summary.json').read_bytes())
    r.require(summary['status'] == 'completed' and protocol['checkpoint_updates'] == 0, 'Incomplete source run')
    decoder, voc = r.load_voc_and_decoder()
    del voc
    contract = r.old.CONTRACT
    rows = []
    receipt = {'status': 'failed', 'checkpoint_updates': 0}
    started = time.monotonic()
    r.tp.atomic_json(args.out / 'protocol.json', {
        'crop_run': str(args.crop_run), 'crop_protocol_sha256': r.tp.sha256_file(args.crop_run / 'protocol.json'),
        'crop_summary_sha256': r.tp.sha256_file(args.crop_run / 'summary.json'),
        'script_sha256': r.tp.sha256_file(Path(__file__)), 'decoder_sha256': contract['decoder_sha256'],
        'decision': 'locate temporal/content degradation already at② output; static feature variance is not proof of word identity',
        'checkpoint_updates': 0, 'borrowed_real': True,
    })
    def metrics(x, real, mask):
        values, ref = x[mask], real[mask]
        adjacent_mask = mask[1:] & mask[:-1]
        adjacent = (x[1:] - x[:-1])[adjacent_mask]
        reference_adjacent = (real[1:] - real[:-1])[adjacent_mask]
        dx, dy = adjacent.flatten(), reference_adjacent.flatten()
        return {'mae_to_real': float((values - ref).abs().mean()),
                'temporal_centered_rms': float((values - values.mean(0)).square().mean().sqrt()),
                'reference_temporal_centered_rms': float((ref - ref.mean(0)).square().mean().sqrt()),
                'adjacent_mae': float(adjacent.abs().mean()),
                'reference_adjacent_mae': float(reference_adjacent.abs().mean()),
                'adjacent_ratio': float(adjacent.abs().mean() / reference_adjacent.abs().mean().clamp_min(1e-12)),
                'adjacent_cosine': float(t.nn.functional.cosine_similarity(dx, dy, dim=0))}
    try:
        with t.inference_mode():
            for pair in summary['pairs']:
                key = pair['id']
                path = args.crop_run / 'tensors' / f'{key}.pt'
                r.require(r.tp.sha256_file(path) == pair['tensor_sha256'], 'Tensor source changed')
                data = t.load(path, map_location='cpu', weights_only=True)
                target = data['target']
                n, k = target.shape[0], data['cropped'].shape[0]
                word_start, word_end = next(p['seconds_intersection'] for p in json.loads((args.root / '实验/旧二换词-SeQPdc/protocol.json').read_bytes())['pairs'] if p['id'] == key)
                times = contract['first_frame_seconds'] + t.arange(n) * contract['frame_step_seconds']
                masks = {'word': (times >= word_start) & (times < word_end), 'suffix': t.arange(n) >= k}
                tracks = {'real': target, 'cropped_A': data['rollout'][0], 'cropped_B': data['rollout'][1],
                          'full_encoded_A': data['full_encoded_rollout'][0],
                          'teacher_A': data['full_real_teacher_A_diagnostic']}
                feature = {name: {region: metrics(value, target, mask) for region, mask in masks.items()} for name, value in tracks.items()}
                acoustic_lengths = t.tensor([n])
                mel_lengths = r.old.MEL_SAMPLE_RATE * (contract['receptive_field'] + (acoustic_lengths - 1) * contract['stride']) // (contract['sample_rate'] * r.old.MEL_HOP) + 1
                mels = {name: decoder(value.unsqueeze(0), acoustic_lengths, mel_lengths,
                                     first_frame_seconds=contract['first_frame_seconds'], frame_step_seconds=contract['frame_step_seconds'])[0]
                        for name, value in tracks.items()}
                mel_times = t.arange(int(mel_lengths.item())) * r.old.MEL_HOP / r.old.MEL_SAMPLE_RATE
                mel_mask = (mel_times >= word_start) & (mel_times < word_end)
                mel = {name: metrics(value, mels['real'], mel_mask) for name, value in mels.items()}
                rows.append({'id': key, 'n': n, 'k': k, 'features': feature, 'mel_word': mel,
                             'paired_cropped_word_mae': float((tracks['cropped_A'] - tracks['cropped_B'])[masks['word']].abs().mean())})
                print(f'BOUNDARY {key}', flush=True)
        r.tp.atomic_json(args.out / 'summary.json', {'status': 'completed', 'rows': rows, 'checkpoint_updates': 0})
        receipt['status'] = 'completed'
    except BaseException as error:
        receipt['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        receipt['seconds'] = time.monotonic() - started
        r.tp.atomic_json(args.out / 'exit.json', receipt)


if __name__ == '__main__':
    main()
