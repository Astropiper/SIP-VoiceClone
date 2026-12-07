#!/usr/bin/env python3
"""Expand-only stage-2 text model training from the frozen C7 parent.

The model, loss, and feature contract stay unchanged.  Only the training rows
change.  New vocabulary rows are appended after the parent's 893 entries;
their embeddings are initialized from the parent mean with a fixed seed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path('/data/wsl/语音信息合成')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from condition_model_fullrank import Config, Model  # noqa: E402

CAP = 640


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def atomic_save(path: Path, value) -> None:
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def batch(rows, indices, device):
    chosen = [rows[index] for index in indices]
    tokens = pad_sequence([row['tokens'] for row in chosen], batch_first=True).to(device)
    lengths = torch.tensor([len(row['tokens']) for row in chosen], device=device)
    features = pad_sequence([row['features'].float() for row in chosen], batch_first=True).to(device)
    feature_lengths = torch.tensor([len(row['features']) for row in chosen], device=device)
    durations = pad_sequence([row['durations'] for row in chosen], batch_first=True).to(device)
    return tokens, lengths, features, feature_lengths, durations


def indices_for(rows, step, seed, size):
    generator = random.Random(seed + step)
    anchor = generator.randrange(len(rows))
    candidates = generator.sample(range(len(rows)), min(36, len(rows)))
    return sorted(candidates, key=lambda index: abs(len(rows[index]['features']) - len(rows[anchor]['features'])))[:size]


def warm_start(model, checkpoint: Path, cache, seed):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    saved_config = state['config']
    expected = asdict(model.config)
    for key in ('width', 'blocks', 'acoustic_dim', 'field_width'):
        if saved_config.get(key) != expected[key]:
            raise SystemExit(f'parent config mismatch: {key}')
    if not torch.equal(state['model']['center'], cache['center']) or not torch.equal(state['model']['scale'], cache['scale']):
        raise SystemExit('parent normalization mismatch')
    parent_vocab = state['vocab']
    if cache['vocab'][:len(parent_vocab)] != parent_vocab:
        raise SystemExit('vocabulary prefix changed')
    target = model.state_dict()
    loaded, extended = [], []
    generator = torch.Generator().manual_seed(seed)
    for key, value in state['model'].items():
        if key == 'embedding.weight':
            old = value.shape[0]
            if value.shape[1] != target[key].shape[1] or old > target[key].shape[0]:
                raise SystemExit('embedding shape mismatch')
            target[key][:old] = value
            mean = value.mean(0)
            noise = torch.randn(target[key].shape[0] - old, value.shape[1], generator=generator)
            target[key][old:] = mean + 0.02 * noise
            extended.append({'key': key, 'old_rows': old, 'new_rows': target[key].shape[0] - old})
            continue
        if key not in target or tuple(target[key].shape) != tuple(value.shape):
            raise SystemExit(f'parent tensor mismatch: {key}')
        target[key] = value
        loaded.append(key)
    model.load_state_dict(target, strict=True)
    return {'parent_sha256': sha256_file(checkpoint), 'loaded_count': len(loaded), 'extended': extended,
            'parent_vocab': len(parent_vocab), 'vocab': len(cache['vocab'])}


def save_checkpoint(path, model, optimizer, step, cache, cache_hash, parent_sha, resume_sha, args, elapsed):
    atomic_save(path, {
        'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step,
        'arm': 'direct', 'config': asdict(model.config), 'vocab': cache['vocab'],
        'contract': cache['contract'], 'cache_sha256': cache_hash, 'seed': args.seed,
        'schedule_steps': args.steps, 'parent_sha256': parent_sha, 'resume_from_sha256': resume_sha,
        'mode': 'expanded_direct_duration', 'delta_weight': args.delta, 'var_weight': args.var,
        'duration_weight': args.duration_weight, 'total_duration_weight': args.total_duration_weight,
        'train_seconds': elapsed, 'code_sha256': sha256_file(Path(__file__)),
    })
    write_json(path.with_suffix('.json'), {'step': step, 'sha256': sha256_file(path), 'bytes': path.stat().st_size})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--init', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--until', type=int)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--field-width', type=int, default=768)
    parser.add_argument('--width', type=int, default=192)
    parser.add_argument('--blocks', type=int, default=6)
    parser.add_argument('--delta', type=float, default=2.0)
    parser.add_argument('--var', type=float, default=.3)
    parser.add_argument('--duration-weight', type=float, default=0.1)
    parser.add_argument('--total-duration-weight', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=32001)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seconds', type=float, default=2400)
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--save-every', type=int, default=2000)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    until = args.until or args.steps
    if not (0 < until <= args.steps):
        parser.error('until must be within the scheduled steps')
    os.umask(0o077)
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable')
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    cache_hash = sha256_file(args.data)
    cache = torch.load(args.data, map_location='cpu', weights_only=True)
    config = Config(vocab_size=len(cache['vocab']), width=args.width, blocks=args.blocks,
                    acoustic_dim=768, field_width=args.field_width,
                    delta_weight=args.delta, var_weight=args.var)
    model = Model(config, cache['center'], cache['scale']).to(device)
    warm = warm_start(model, args.init, cache, args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    start_step, elapsed = 1, 0.0
    resume_sha = None
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=True)
        if state['cache_sha256'] != cache_hash or state['arm'] != 'direct':
            raise SystemExit('resume checkpoint/data mismatch')
        if state['config'] != asdict(config) or state['vocab'] != cache['vocab']:
            raise SystemExit('resume architecture/vocabulary mismatch')
        if state['schedule_steps'] != args.steps:
            raise SystemExit('resume schedule mismatch')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        start_step = int(state['step']) + 1
        elapsed = float(state.get('train_seconds', 0.0))
        resume_sha = sha256_file(args.resume)
    write_json(args.out / 'protocol.json', {
        'stage': 'expanded_fullrank_direct_duration', 'data': str(args.data), 'data_sha256': cache_hash,
        'init': str(args.init), 'init_sha256': sha256_file(args.init), 'resume': str(args.resume) if args.resume else None,
        'resume_sha256': resume_sha, 'steps': args.steps, 'until': until, 'lr': args.lr,
        'delta_weight': args.delta, 'var_weight': args.var,
        'duration_weight': args.duration_weight, 'total_duration_weight': args.total_duration_weight,
        'seed': args.seed, 'device': str(device),
        'batch': 6, 'rows': len(cache['rows']), 'vocab': len(cache['vocab']), 'config': asdict(config),
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'warm_start': warm, 'seconds_budget': args.seconds, 'deadline_epoch': args.deadline,
    })
    started = time.monotonic()
    progress = {'status': 'failed', 'step': start_step - 1, 'checkpoints': []}
    try:
        with (args.out / 'metrics.jsonl').open('x') as log:
            for step in range(start_step, until + 1):
                now = time.monotonic() - started
                if args.deadline is not None and time.time() >= args.deadline:
                    progress['status'] = 'deadline_stop'
                    break
                if elapsed + now > args.seconds:
                    progress['status'] = 'budget_stop'
                    break
                indices = indices_for(cache['rows'], step, args.seed, 6)
                tokens, lengths, features, feature_lengths, durations = batch(cache['rows'], indices, device)
                lr = args.lr * min(1.0, step / 200.0) * (0.1 + 0.9 * .5 * (1.0 + math.cos(math.pi * step / args.steps)))
                for group in optimizer.param_groups:
                    group['lr'] = lr
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss, acoustic, duration_loss = model.loss(
                    tokens, lengths, features, feature_lengths, durations, 'direct', None,
                    duration_weight=args.duration_weight, total_duration_weight=args.total_duration_weight)
                if not bool(loss.isfinite()):
                    raise RuntimeError(f'non-finite loss at {step}')
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                progress['step'] = step
                record = {'step': step, 'seconds': now, 'train_seconds': elapsed + now, 'loss': float(loss.detach()),
                          'acoustic': float(acoustic.detach()), 'duration': float(duration_loss.detach()),
                          'gradient_norm': float(gradient_norm), 'lr': lr, 'indices': indices,
                          'memory_allocated': int(torch.cuda.memory_allocated() // 1024) if device.type == 'cuda' else 0,
                          'memory_reserved': int(torch.cuda.memory_reserved() // 1024) if device.type == 'cuda' else 0}
                log.write(json.dumps(record) + '\n'); log.flush()
                if step == 1 or step % 100 == 0 or step == until:
                    print(json.dumps(record), flush=True)
                if step % args.save_every == 0 or step == until:
                    path = args.out / f'text-{step:05d}.pt'
                    save_checkpoint(path, model, optimizer, step, cache, cache_hash, warm['parent_sha256'], resume_sha, args, elapsed + now)
                    progress['checkpoints'].append({'step': step, 'path': str(path), 'sha256': sha256_file(path)})
                    write_json(args.out / 'progress.json', progress)
        if progress['status'] == 'failed':
            progress['status'] = 'completed' if progress['step'] == args.steps else 'completed_observation'
        if progress['step'] > start_step - 1 and (not progress['checkpoints'] or progress['checkpoints'][-1]['step'] != progress['step']):
            last = progress['step']
            path = args.out / f'text-{last:05d}.pt'
            save_checkpoint(path, model, optimizer, last, cache, cache_hash, warm['parent_sha256'], resume_sha, args, elapsed + time.monotonic() - started)
            progress['checkpoints'].append({'step': last, 'path': str(path), 'sha256': sha256_file(path)})
    except BaseException as error:
        progress['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        progress['seconds'] = time.monotonic() - started
        progress['train_seconds'] = elapsed + progress['seconds']
        progress['device'] = str(device)
        progress['gpu_peak_memory_allocated_mib'] = int(torch.cuda.max_memory_allocated() // (1024 * 1024)) if device.type == 'cuda' else 0
        write_json(args.out / 'exit.json', progress)
    print(json.dumps({'DONE': progress['status'], 'step': progress['step'], 'seconds': progress['seconds']}, ensure_ascii=False), flush=True)
    return 0 if progress['status'] in ('completed', 'completed_observation', 'budget_stop', 'deadline_stop') else 1


if __name__ == '__main__':
    raise SystemExit(main())
