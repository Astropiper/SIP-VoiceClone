#!/usr/bin/env python3
"""Continue the frozen 200k fusion run to 300k from its best checkpoint.

This is a deliberately separate script so the original 200k protocol and
source identity stay untouched. It reuses the trainer primitives in
experiment.py, restores model/optimizer/RNG, rebuilds the natural-sampler
epoch order at the parent step, and uses a conservative 115k cosine fine-tune
(2e-5 -> 0). It is a control run for "does more steps reduce noise?", not the
noise-aware candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import BatchSampler

HERE = Path(__file__).resolve().parent


def load_trainer():
    spec = importlib.util.spec_from_file_location('frozen_trainer', HERE / 'experiment.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--valid', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=300000)
    parser.add_argument('--seed', type=int, default=29)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--eval-every', type=int, default=5000)
    args = parser.parse_args()

    trainer = load_trainer()
    trainer.SOFT_DEADLINE = args.deadline
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)

    train = trainer.load_cache(args.train, args.cache)
    valid = trainer.load_cache(args.valid, args.cache)
    manifest = trainer.rows(args.train)
    if len(manifest) != len(train):
        raise ValueError('Training manifest and cache length differ')

    parent = torch.load(args.parent, map_location='cpu', weights_only=True)
    pc = parent['contract']
    if parent.get('arm') != 'fusion' or pc.get('arm') != 'fusion':
        raise ValueError('Parent is not a fusion run')
    if pc.get('train_sha256') != sha(args.train) or pc.get('valid_sha256') != sha(args.valid):
        raise ValueError('Parent data identity differs')
    if pc.get('seed') != args.seed or pc.get('sampler') != 'natural':
        raise ValueError('Parent seed/sampler differs')
    if pc.get('model_config') != asdict(trainer.MelDecoderConfig(acoustic_dim=1536, width=256, layers=6)):
        raise ValueError('Parent model config differs')
    start = int(parent['update'])
    if not 0 < start < args.steps:
        raise ValueError('Parent update must be below target steps')

    device = torch.device(args.device)
    config = trainer.MelDecoderConfig(**pc['model_config'])
    model = trainer.MelDecoder(config).to(device)
    model.load_state_dict(parent['model'])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    opt.load_state_dict(parent['optimizer'])
    torch.set_rng_state(parent['rng_cpu'].cpu())
    torch.cuda.set_rng_state(parent['rng_cuda'].cpu(), device)

    contract = {
        'arm': 'fusion', 'steps': args.steps, 'seed': args.seed, 'batch_size': 2,
        'sampler': 'natural', 'weights_sha256': None,
        'train_sha256': sha(args.train), 'valid_sha256': sha(args.valid),
        'model_config': asdict(config),
        'sources': dict(trainer.source_identity(), **{str(Path(__file__)): sha(Path(__file__))}),
        'parent': {'sha256': sha(args.parent), 'update': start,
                   'best_loss': parent.get('best_loss'),
                   'contract_steps': pc.get('steps')},
        'lr_schedule': {'kind': 'cosine', 'start_step': start, 'target_step': args.steps,
                        'peak': args.lr, 'end': 0.0},
    }
    trainer.atomic_json(args.out / 'protocol.json', dict(contract, deadline=args.deadline))

    frames = np.asarray([len(r['mel']) for r in train], dtype=np.int64)
    batches_per_epoch = math.ceil(len(train) / 2)
    epoch = -1
    batches = None
    order = None
    step = start
    best = math.inf
    running_sum = running_frames = 0
    started = time.monotonic()
    status = 'failed'

    def lr_at(step):
        if step >= args.steps:
            return 0.0
        progress = (step - start) / max(1, args.steps - start)
        return args.lr * 0.5 * (1 + math.cos(math.pi * progress))

    def payload():
        return {'stage': 'train-mel-extend', 'version': 1, 'model_config': asdict(config),
                'model': model.state_dict(), 'optimizer': opt.state_dict(),
                'update': step, 'best_loss': best, 'contract': contract,
                'encoder_sha256': train[0]['encoder_id'], 'arm': 'fusion',
                'rng_cpu': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state(device)}

    def run_update(indices):
        opt.zero_grad(set_to_none=True)
        lr = lr_at(step)
        for group in opt.param_groups:
            group['lr'] = lr
        loss, count, *_ = trainer.predict(model, train, indices, 'fusion', device)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite gradients')
        opt.step()
        return float(loss.detach()), count, lr

    try:
        while step < args.steps:
            trainer.deadline_check(args.deadline)
            wanted_epoch = step // batches_per_epoch
            if wanted_epoch != epoch:
                epoch = wanted_epoch
                order = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
                batches = list(BatchSampler(order, 2, drop_last=False))
                if step == start:
                    trainer.atomic_json(args.out / 'batch-order-start.json', {
                        'epoch': epoch, 'step': step, 'rows': len(order),
                        'sha256': hashlib.sha256(np.asarray(order, dtype='<i8').tobytes()).hexdigest(),
                        'seed': args.seed})
            indices = batches[step % batches_per_epoch]
            loss, count, lr = run_update(indices)
            step += 1
            running_sum += loss * count
            running_frames += count
            if step % 250 == 0 or step == args.steps:
                record = {'split': 'train', 'update': step, 'loss': running_sum / running_frames,
                          'lr': lr, 'elapsed_s': time.monotonic() - started}
                with (args.out / 'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
                print(json.dumps(record), flush=True)
                running_sum = running_frames = 0
            if step % args.eval_every == 0 or step == args.steps:
                val = trainer.evaluate(model, valid, 'fusion', device)
                if not math.isfinite(val):
                    raise FloatingPointError('Nonfinite validation')
                improved = val < best
                if improved:
                    best = val
                    trainer.atomic_save(args.out / 'best.pt', payload())
                trainer.atomic_save(args.out / 'last.pt', payload())
                record = {'split': 'validation', 'update': step, 'loss': val,
                          'best_checkpoint': improved}
                with (args.out / 'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
                print(json.dumps(record), flush=True)
        status = 'completed'
    except TimeoutError:
        status = 'deadline_stopped'
        trainer.atomic_save(args.out / 'last.pt', payload())
    finally:
        trainer.atomic_json(args.out / 'exit.json', {
            'status': status, 'update': step, 'target': args.steps, 'parent_update': start,
            'best_loss': best if math.isfinite(best) else None,
            'elapsed_s': time.monotonic() - started})


if __name__ == '__main__':
    main()
