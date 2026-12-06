"""Compare frozen checkpoints and held/trained examples; no updates or audio export."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.root != Path('/data/wsl/语音信息合成'):
        raise ValueError('Pinned helper root is required')
    os.umask(0o077)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    sys.path.insert(0, str(args.root / '实验/第二步文字接续-PoBen5'))
    import run_text as r
    t = r.torch
    r.require(t.version.cuda is None and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only required')
    t.set_num_threads(6)
    t.set_num_interop_threads(1)
    exp = args.root / '实验'
    files = [exp / '第二步文字接续-PoBen5/develop-001/text-1600.pt',
             exp / '旧二续练-hy0Q0B/snapshots/text-6400.pt',
             exp / '旧二扩量-14MK2H/snapshots/text-22400.pt',
             exp / '旧二扩量-14MK2H/snapshots/text-38400.pt']
    pins = {str(path): r.tp.sha256_file(path) for path in files}
    selected = exp / '旧二扩量-14MK2H/selected.jsonl'
    r.require(r.tp.sha256_file(selected) == '75ce137e09c4f1ca12e1e31e587f13d424714ff1cb90fb26b66308b0c861bedf', 'Training selection changed')
    training = [json.loads(line) for line in selected.read_text().splitlines()]
    # Freeze first eight original training examples, not chosen by their results.
    dev = r.manifest(r.old.DEV)
    sample_specs = [('dev', i + 1, row) for i, row in enumerate(dev)] + [('train', i + 1, row) for i, row in enumerate(training[:8])]
    r.tp.atomic_json(args.out / 'protocol.json', {
        'checkpoint_sha256': pins, 'script_sha256': r.tp.sha256_file(Path(__file__)),
        'text_source_sha256': r.tp.sha256_file(args.root / '程序/SIP-VoiceClone/tts/text.py'),
        'training_selection_sha256': r.tp.sha256_file(selected), 'train_indices': list(range(1, 9)),
        'shuffle_seed': 0, 'frames': 'each full true n', 'threads': 6,
        'diagnostic': 'full real features as shifted teacher history; not pure-text synthesis; no training',
        'decision': 'test whether longer actual training made model use ordered text; test known training examples to distinguish held-only generalization',
        'checkpoint_updates': 0,
    })
    rows = []
    hub = r.load_hub()
    started = time.monotonic()
    receipt = {'status': 'failed', 'checkpoint_updates': 0}
    try:
        targets = [(kind, i, row, r.encode(hub, row, development=kind == 'dev').unsqueeze(0)) for kind, i, row in sample_specs]
        hub.close()
        for ck in files:
            model, vocab = r.reload(ck)
            model.requires_grad_(False)
            step = json.loads(ck.with_suffix('.json').read_bytes())['step']
            with t.inference_mode():
                for kind, index, row, target in targets:
                    ids = vocab.encode(row['text'])
                    r.require(r.UNK_ID not in ids, 'Unknown sample token')
                    positions = [j for j, token in enumerate(ids) if vocab.tokens[token] not in (',', '.', '!', '?', ';', ':', "'", '-')]
                    reordered = [ids[j] for j in positions]
                    random.Random(0).shuffle(reordered)
                    shuffled = ids.copy()
                    for j, value in zip(positions, reordered, strict=True):
                        shuffled[j] = value
                    tokens = t.tensor([ids, shuffled])
                    sizes = t.tensor([len(ids)] * 2)
                    n = target.shape[1]
                    lengths = t.tensor([n] * 2)
                    baseline = model(tokens, sizes, target.expand(2, -1, -1), lengths).prediction
                    memory, padding = model._encode(tokens[:1], sizes[:1])
                    mean_memory = memory.mean(1, keepdim=True).expand_as(memory)
                    shifted = t.cat((t.zeros_like(target[:, :1]), target[:, :-1]), dim=1)
                    hidden = model._decode(shifted, mean_memory, padding, t.arange(n)[None, :] > t.arange(n)[:, None])
                    mean_pred = model.frame_output(hidden)
                    handles = []
                    def remove_text(module, inputs, output):
                        return (t.zeros_like(output[0]), output[1])
                    try:
                        for layer in model.decoder.layers:
                            handles.append(layer.multihead_attn.register_forward_hook(remove_text))
                        removed = model(tokens, sizes, target.expand(2, -1, -1), lengths).prediction
                    finally:
                        for handle in handles:
                            handle.remove()
                    t.testing.assert_close(removed[0], removed[1], atol=1e-7, rtol=1e-7)
                    def mae(pred):
                        return float((pred - target[0]).abs().mean())
                    rows.append({'step': step, 'kind': kind, 'id': f'{index:04}', 'frames': n,
                                 'correct_mae': mae(baseline[0]), 'shuffle_mae': mae(baseline[1]),
                                 'no_text_mae': mae(removed[0]), 'mean_memory_mae': mae(mean_pred[0]),
                                 'shuffle_prediction_delta': float((baseline[0] - baseline[1]).abs().mean()),
                                 'no_text_prediction_delta': float((baseline[0] - removed[0]).abs().mean()),
                                 'mean_memory_prediction_delta': float((baseline[0] - mean_pred[0]).abs().mean()),
                                 'persistence_mae': mae(shifted[0]),
                                 'target_adjacent_mae': float((target[:, 1:] - target[:, :-1]).abs().mean()),
                                 'no_text_branch_identity_max': float((removed[0] - removed[1]).abs().max())})
            print(f'AUDITED step={step} samples={len(targets)}', flush=True)
        r.tp.atomic_json(args.out / 'summary.json', {'status': 'completed', 'rows': rows, 'checkpoint_updates': 0})
        r.require(all(r.tp.sha256_file(path) == pins[str(path)] for path in files), 'Checkpoint changed')
        receipt['status'] = 'completed'
    except BaseException as error:
        receipt['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        hub.close()
        receipt['seconds'] = time.monotonic() - started
        r.tp.atomic_json(args.out / 'exit.json', receipt)


if __name__ == '__main__':
    main()
