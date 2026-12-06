"""Recoverable, same-batch comparison of direct and flow acoustic generation."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
import torch
from torch.nn.utils.rnn import pad_sequence
from condition_model import Config, Model
from score_compare import r, evaluate


def digest(path):
    return r.tp.sha256_file(path)


def batch(rows, indices):
    chosen = [rows[i] for i in indices]
    return (pad_sequence([row['tokens'] for row in chosen], batch_first=True),
            torch.tensor([len(row['tokens']) for row in chosen]),
            pad_sequence([row['features'].float() for row in chosen], batch_first=True),
            torch.tensor([len(row['features']) for row in chosen]),
            pad_sequence([row['durations'] for row in chosen], batch_first=True))


def indices_for(rows, step, seed, size):
    generator = random.Random(seed + step)
    anchor = generator.randrange(len(rows))
    candidates = generator.sample(range(len(rows)), min(36, len(rows)))
    return sorted(candidates, key=lambda i: abs(len(rows[i]['features']) - len(rows[anchor]['features'])))[:size]


def update(model, optimizer, cfg, arm, indices, lr, noise):
    model.train()
    for group in optimizer.param_groups:
        group['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    loss, acoustic, duration = model.loss(*batch(cfg['rows'], indices), arm, noise)
    r.require(bool(loss.isfinite()), 'Nonfinite objective')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return {'loss': float(loss.detach()), 'acoustic': float(acoustic.detach()), 'duration': float(duration.detach()),
            'gradient_norm': float(norm), 'lr': lr, 'indices': indices}


def save(path, model, optimizer, noise, step, arm, cfg, cache_hash, seed, schedule_steps):
    r.tp.atomic_torch_save(path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                                'noise_rng': noise.get_state(), 'torch_rng': torch.get_rng_state(),
                                'step': step, 'arm': arm, 'config': asdict(model.config), 'vocab': cfg['vocab'],
                                'contract': cfg['contract'], 'cache_sha256': cache_hash, 'seed': seed,
                                'schedule_steps': schedule_steps})
    r.tp.atomic_json(path.with_suffix('.json'), {'step': step, 'sha256': digest(path)})


def restore(path, cfg, cache_hash):
    receipt = json.loads(path.with_suffix('.json').read_bytes())
    r.require(receipt['sha256'] == digest(path), 'Checkpoint digest mismatch')
    state = torch.load(path, map_location='cpu', weights_only=True)
    r.require(state['cache_sha256'] == cache_hash and state['contract'] == cfg['contract'] and state['vocab'] == cfg['vocab'], 'Checkpoint data mismatch')
    model = Model(Config(**state['config']), cfg['center'], cfg['scale'])
    model.load_state_dict(state['model'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    optimizer.load_state_dict(state['optimizer'])
    noise = torch.Generator().manual_seed(0)
    noise.set_state(state['noise_rng'])
    torch.set_rng_state(state['torch_rng'])
    return model, optimizer, noise, state


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=('direct', 'flow'), required=True)
    parser.add_argument('--steps', type=int, default=12000)
    parser.add_argument('--seed', type=int, default=22201)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--seconds', type=float, default=5400)
    parser.add_argument('--width', type=int, default=192)
    parser.add_argument('--blocks', type=int, default=6)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if args.arm == 'flow':
        raise SystemExit('flow arm is blocked: 768-d noise update through a 192-d output bottleneck; see 结果.md')

    os.umask(0o077)
    r.require(torch.version.cuda is None, 'CPU-only')
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    cache_hash = digest(args.data)
    cfg = torch.load(args.data, map_location='cpu', weights_only=True)
    r.require(cfg['contract'] == r.old.CONTRACT and len(cfg['rows']) >= 2, 'Data contract mismatch')
    for row in cfg['rows']:
        r.require(row['tokens'].ndim == 1 and len(row['tokens']) == len(row['durations']) and int(row['durations'].sum()) == len(row['features']), 'Training alignment mismatch')
        r.require(bool((row['durations'] > 0).all()) and r.UNK_ID not in row['tokens'], 'Invalid duration/token')
    torch.manual_seed(args.seed)
    model = Model(Config(len(cfg['vocab']), args.width, args.blocks), cfg['center'], cfg['scale'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    noise = torch.Generator().manual_seed(args.seed + 1)
    start_step = 0
    if args.resume:
        model, optimizer, noise, state = restore(args.resume, cfg, cache_hash)
        r.require(state['arm'] == args.arm and state['seed'] == args.seed and state['schedule_steps'] == args.steps, 'Resume arm/seed/schedule mismatch')
        start_step = state['step']
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    r.tp.atomic_json(args.out / 'protocol.json', {'arm': args.arm, 'steps': args.steps, 'seed': args.seed,
                   'cache_sha256': cache_hash, 'model_config': asdict(model.config), 'parameters': sum(p.numel() for p in model.parameters()),
                   'smoke': args.smoke, 'threads': 6, 'batch': 6, 'max_seconds': args.seconds,
                   'model_source_sha256': digest(Path(__file__).with_name('condition_model.py')),
                   'script_sha256': digest(Path(__file__)), 'resume': str(args.resume) if args.resume else None,
                   'start_step': start_step, 'initial_sha256': hashlib.sha256(b''.join(value.numpy().tobytes() for value in initial.values())).hexdigest()})
    started = time.monotonic()
    progress = {'status': 'failed', 'step': start_step, 'scored': []}
    try:
        if args.smoke:
            first = update(model, optimizer, cfg, args.arm, [0, 1], .0003, noise)
            path = args.out / 'smoke-1.pt'
            save(path, model, optimizer, noise, 1, args.arm, cfg, cache_hash, args.seed, 2)
            second = update(model, optimizer, cfg, args.arm, [0, 1], .0003, noise)
            uninterrupted = {name: value.clone() for name, value in model.state_dict().items()}, optimizer.state_dict(), noise.get_state()
            reloaded, opt2, noise2, state = restore(path, cfg, cache_hash)
            repeated = update(reloaded, opt2, cfg, args.arm, [0, 1], .0003, noise2)
            r.require(second == repeated and same(uninterrupted, (reloaded.state_dict(), opt2.state_dict(), noise2.get_state())), 'Restore changed next update')
            model.eval()
            ids = cfg['rows'][0]['tokens'][None]
            features, lengths, *_ = model.generate(ids, torch.tensor([ids.shape[1]]), args.arm)
            decoder, voc = r.load_voc_and_decoder()
            rendered = r.render(decoder, voc, features, int(lengths.item()), args.out / 'smoke.wav')
            r.tp.atomic_json(args.out / 'smoke.json', {'first': first, 'second': second, 'restored_update_identical': True, 'rendered': rendered})
            progress.update({'status': 'completed', 'step': 2})
            return
        with (args.out / 'metrics.jsonl').open('x') as log:
            for step in range(start_step + 1, args.steps + 1):
                elapsed = time.monotonic() - started
                if elapsed > args.seconds:
                    path = args.out / f'text-{progress["step"]:05d}.pt'
                    if not path.exists():
                        save(path, model, optimizer, noise, progress['step'], args.arm, cfg, cache_hash, args.seed, args.steps)
                    progress['status'] = 'budget_stop'
                    return
                indices = indices_for(cfg['rows'], step, args.seed, 6)
                lr = .0003 * min(1., step / 200) * (.3 + .7 * .5 * (1 + math.cos(math.pi * min(step, args.steps) / args.steps)))
                values = update(model, optimizer, cfg, args.arm, indices, lr, noise)
                progress['step'] = step
                log.write(json.dumps({'step': step, 'seconds': elapsed, **values}) + '\n')
                log.flush()
                if step == start_step + 1 or step % 200 == 0:
                    print(json.dumps({'step': step, 'seconds': elapsed, **values}), flush=True)
                if step % 2000 == 0 or step == args.steps:
                    path = args.out / f'text-{step:05d}.pt'
                    save(path, model, optimizer, noise, step, args.arm, cfg, cache_hash, args.seed, args.steps)
                    loaded, _, _, state = restore(path, cfg, cache_hash)
                    r.require(state.get('schedule_steps') == args.steps, 'Saved schedule mismatch')
                    r.require(same(model.state_dict(), loaded.state_dict()), 'Saved model differs')
                    evaluate(loaded, cfg, args.arm, args.out / f'score-{step:05d}', step, train_examples=4)
                    progress['scored'].append(step)
                    model.train()
        r.require(not same(initial, model.state_dict()), 'No model update')
        progress['status'] = 'completed'
    except BaseException as error:
        progress['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        progress['seconds'] = time.monotonic() - started
        r.tp.atomic_json(args.out / 'exit.json', progress)


if __name__ == '__main__':
    main()
