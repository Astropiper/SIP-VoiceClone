"""Measure the frozen 1/2/4-hop log-Mel diagnostics on a published snapshot."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean

HOPS = (1, 2, 4)
DEV_SHA = '02f0fa2a31a03ba6f6314282a45508f4053234ecbf4835b9cdf78a2e57a46cc6'


def lag_metrics(pred, target):
    if pred.shape != target.shape or pred.ndim != 2 or len(target) <= max(HOPS):
        raise ValueError('Insufficient aligned Mel frames')
    pairs = len(target) - max(HOPS)
    results = {}
    for lag in HOPS:
        # The historical diagnostic subtracts in the model dtype and measures in float64.
        p = (pred[lag:lag + pairs] - pred[:pairs]).double()
        y = (target[lag:lag + pairs] - target[:pairs]).double()
        mae, reference, amplitude = (float(x.abs().mean()) for x in (p-y, y, p))
        if reference <= 0 or not all(map(math.isfinite, (mae, reference, amplitude))):
            raise ValueError('Invalid difference statistic')
        results[str(lag)] = {'mae': mae, 'reference_amplitude': reference,
                             'relative_mae': mae / reference, 'amplitude_ratio': amplitude / reference}
    return results


def average(rows):
    return {str(lag): {k: mean(row[str(lag)][k] for row in rows) for k in rows[0][str(lag)]}
            for lag in HOPS}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    import torch
    import train_delta as trainer
    from tts.data import Clip, CleanDataset, MEL_SAMPLE_RATE, collate_clean
    from tts.mel import MEL_HOP

    trainer.require(torch.version.cuda is None, 'CPU-only torch is required')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    train = trainer.tp
    dev = trainer.PAIR / 'cases.jsonl'
    trainer.require_sha(dev, DEV_SHA)
    rows = [json.loads(line) for line in dev.read_text(encoding='utf-8').splitlines() if line.strip()]
    trainer.require(len(rows) == 9 and len({r['source'] for r in rows}) == 4, 'Unexpected development coverage')
    for row in rows:
        path = Path(row['audio']).resolve(strict=True)
        trainer.require(path.parent == dev.parent / 'case-audio', 'Audio outside fixed development directory')
        trainer.require_sha(path, row['sha256'])

    path = args.checkpoint.resolve(strict=True)
    trainer.require(not args.checkpoint.is_symlink(), 'Require a published named checkpoint')
    checkpoint = trainer.read_snapshot(path)
    digest = train.sha256_file(path)
    update = checkpoint['update']
    if path == trainer.INIT:
        trainer.require(digest == trainer.INIT_SHA, 'Starting checkpoint hash differs')
        trainer.validate_init(checkpoint)
        weight = None
    else:
        trainer.validate_identity(checkpoint, update)
        weight = checkpoint['delta_weight']
        trainer.require(path.name == trainer.snapshot_name(update, 'formal') and update in trainer.NODES
                        and checkpoint['format'] == trainer.FORMAT and checkpoint['mode'] == 'formal'
                        and checkpoint['seed'] in trainer.SEEDS and weight in trainer.WEIGHTS
                        and checkpoint['parent_sha256'] == trainer.INIT_SHA
                        and checkpoint['global_update'] == trainer.INIT_GLOBAL_UPDATE + update,
                        'Invalid delta checkpoint lineage')
    seed = checkpoint['seed']
    trainer.pin_vocos()
    decoder = trainer.MelDecoder(trainer.MelDecoderConfig(**trainer.MODEL_CONFIG))
    decoder.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    train.freeze(decoder)
    args.out.mkdir(mode=0o700)
    protocol = {'dev_manifest_sha256': DEV_SHA, 'checkpoint_sha256': digest, 'update': update, 'seed': seed,
                'delta_weight': weight, 'lags': list(HOPS), 'intervals_ms': [1000 * h * MEL_HOP / MEL_SAMPLE_RATE for h in HOPS],
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'torch': str(torch.__version__), 'threads': 2, 'device': 'cpu', 'feature_id': trainer.FEATURE_ID,
                'vocos_revision': trainer.VOCOS_REV, 'mask': 'common T-4 valid starts at all lags, all Mel bins'}
    train.atomic_json(args.out / 'protocol.json', protocol)
    cpu = torch.device('cpu')
    hub = trainer.LayerEncoder(train.freeze(train.load_hubert(trainer.ENCODER_DIR, cpu)), trainer.FEATURE_LAYER)
    groups = defaultdict(list)
    clips = []
    try:
        trainer.require(hub.content_id == trainer.ENCODER_ID and hub.layer == 12 and hub.dim == 768,
                        'Unexpected encoder identity')
        extractor = train.load_vocos().feature_extractor
        with torch.no_grad():
            for i, row in enumerate(rows, 1):
                batch = collate_clean([CleanDataset([Clip(row['audio'], row['source'])])[0]])
                f, fl = train.encode_batch(hub, batch['waveforms'], batch['lengths'], cpu)
                mel, ml = train.extract_mel_targets(extractor, batch['mel_waveforms'], batch['mel_waveform_lengths'])
                n = int(ml.item())
                trainer.require(mel.shape == (1, n, 100), 'Unexpected target shape')
                predicted = train.predict_mel(decoder, f, fl, ml, n, hub)[0]
                result = lag_metrics(predicted, mel[0])
                clips.append({'case': f'{i:04d}', 'source': row['source'], 'frames': n,
                              'common_start_pairs': n-max(HOPS), 'lags': result})
                groups[row['source']].append(result)
    finally:
        hub.close()
    trainer.require_sha(path, digest)
    by_source = {source: average(values) for source, values in groups.items()}
    report = {'status': 'completed', **protocol, 'source_macro': average(list(by_source.values())),
              'by_source': by_source, 'clips': clips}
    train.atomic_json(args.out / 'result.json', report)
    print(json.dumps({'out': str(args.out), 'source_macro': report['source_macro']}, allow_nan=False))


if __name__ == '__main__':
    main()
