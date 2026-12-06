"""Read-only representation and gradient diagnostics; no optimizer or weight write."""
import argparse
import inspect
import json
import os
from pathlib import Path
import sys
import time

CK_SHA = '6e28569ccebe38bec07dcf19c82aa938bb904f9e252b933038cdef68659e45dd'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.root.resolve() != Path('/data/wsl/语音信息合成'):
        raise ValueError('Pinned private root required')
    os.umask(0o077)
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    sys.dont_write_bytecode = True
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ[key] = '1'
    exp = a.root / '实验'
    sys.path.insert(0, str(exp / '第二步文字接续-PoBen5'))
    import run_text as r
    t = r.torch
    r.require(t.version.cuda is None, 'CPU-only required')
    t.set_num_threads(6)
    t.set_num_interop_threads(1)
    ck = exp / '旧二扩量-14MK2H/snapshots/text-38400.pt'
    r.require(r.tp.sha256_file(ck) == CK_SHA, 'Checkpoint changed')
    selected = exp / '旧二扩量-14MK2H/selected.jsonl'
    r.require(r.tp.sha256_file(selected) == '75ce137e09c4f1ca12e1e31e587f13d424714ff1cb90fb26b66308b0c861bedf', 'Training manifest changed')
    rows = [json.loads(line) for line in selected.read_text().splitlines()]
    model, vocab = r.reload(ck)
    r.require(r.tp.sha256_file(Path(inspect.getfile(type(model)))) == '3aa5e52e35118cad2346a7279f8ba53b7bc912f12cb96e750748227439fbb386', 'Source changed')
    model.eval().requires_grad_(False)
    features, labels, split = [], [], []
    receipt = {'status': 'failed', 'checkpoint_updates': 0}
    started = time.monotonic()
    try:
        with t.inference_mode():
            for i, row in enumerate(rows):
                ids = t.tensor([vocab.encode(row['text'])])
                memory, padding = model._encode(ids, t.tensor([ids.shape[1]]))
                features.append(memory[0].clone())
                labels.append(ids[0].clone())
                split.extend([i % 5 == 0] * ids.shape[1])
            x, y, held = t.cat(features), t.cat(labels), t.tensor(split)
        # Class centroid and closed-form ridge are diagnostic readouts, not updates to②.
        train_x, train_y, test_x, test_y = x[~held], y[~held], x[held], y[held]
        counts = t.bincount(train_y, minlength=len(vocab))
        seen = counts > 0
        center = train_x.mean(0)
        scale = train_x.std(0).clamp_min(1e-4)
        standardized = (x - center) / scale
        tx, vx = standardized[~held], standardized[held]
        sums = t.zeros(len(vocab), x.shape[1]).index_add_(0, train_y, tx)
        centroids = sums / counts.clamp_min(1)[:, None]
        distance = (vx.square().sum(1, keepdim=True) + centroids.square().sum(1) - 2 * vx @ centroids.T)
        distance[:, ~seen] = t.inf
        centroid_prediction = distance.argmin(1)
        design = t.cat((tx, t.ones(len(tx), 1)), 1)
        onehot = t.nn.functional.one_hot(train_y, num_classes=len(vocab)).float()
        ridge = t.linalg.solve(design.T @ design + t.eye(design.shape[1]) * 1., design.T @ onehot)
        ridge_prediction = (t.cat((vx, t.ones(len(vx), 1)), 1) @ ridge).argmax(1)
        covered = seen[test_y]
        majority = int(counts.argmax())
        metrics = {'training_rows': sum(i % 5 != 0 for i in range(len(rows))), 'held_rows': sum(i % 5 == 0 for i in range(len(rows))),
                   'train_tokens': len(tx), 'held_tokens': len(vx), 'held_unseen_tokens': int((~covered).sum()),
                   'majority_accuracy': float((test_y == majority).float().mean()),
                   'centroid_accuracy': float((centroid_prediction == test_y).float().mean()),
                   'ridge_accuracy': float((ridge_prediction == test_y).float().mean()),
                   'ridge_covered_accuracy': float((ridge_prediction[covered] == test_y[covered]).float().mean())}
        model.requires_grad_(True)
        # One backward call evaluates the existing objective; no optimizer is constructed.
        dev = r.manifest(r.old.DEV)
        hub = r.load_hub()
        try:
            target = r.encode(hub, dev[3], development=True).unsqueeze(0)
        finally:
            hub.close()
        ids = t.tensor([vocab.encode(dev[3]['text'])])
        model.zero_grad(set_to_none=True)
        out = model(ids, t.tensor([ids.shape[1]]), target, t.tensor([target.shape[1]]))
        out.acoustic_loss.backward()
        gradients = {name: float(parameter.grad.norm()) if parameter.grad is not None else None
                     for name, parameter in model.named_parameters()
                     if name in ('token_embedding.weight', 'frame_projection.weight', 'frame_output.weight') or
                     name.endswith('multihead_attn.in_proj_weight') or name.endswith('self_attn.in_proj_weight') and name.startswith('encoder')}
        model.zero_grad(set_to_none=True)
        original = t.load(ck, map_location='cpu', weights_only=True)['model']
        r.require(all(t.equal(value, original[name]) for name, value in model.state_dict().items()), 'Parameters mutated')
        r.tp.atomic_json(a.out / 'summary.json', {'status': 'completed', 'checkpoint_sha256': CK_SHA,
                                               'readout': metrics, 'gradient_norms': gradients,
                                               'checkpoint_updates': 0, 'weights_exactly_unchanged': True,
                                               'scope': 'token identity diagnostic readout; no optimizer, no synthesis grade; row-based split is not unseen-scene guarantee'})
        r.tp.atomic_json(a.out / 'protocol.json', {'script_sha256': r.tp.sha256_file(Path(__file__)), 'checkpoint_sha256': CK_SHA,
                                                 'selected_sha256': r.tp.sha256_file(selected), 'split': 'each fifth row held; no held labels in readout fit',
                                                 'ridge_penalty': 1., 'gradient_case': '0004 acoustic_loss only eval mode'})
        receipt['status'] = 'completed'
        print(json.dumps(metrics), flush=True)
        print(json.dumps(gradients), flush=True)
    except BaseException as error:
        receipt['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        receipt['seconds'] = time.monotonic() - started
        r.tp.atomic_json(a.out / 'exit.json', receipt)


if __name__ == '__main__':
    main()
