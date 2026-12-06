#!/usr/bin/env python3
"""T23-001: verify historical state, migrate old checkpoint, validate save/restore.

This script consumes the original T22-001 script from the server (the one whose
hash is recorded in the historical protocol.json, 86a3d41c...) and never uses
the broken local worktree copy that lacks path/loaded assignments.

Outputs under OUT:
  migrated-06000.pt + .json   explicit migration with schedule_steps=12000
  preflight.json              full verification result
"""
import argparse
import hashlib
import json
import os
import math
import sys
from pathlib import Path

import torch

ROOT = Path('/data/wsl/语音信息合成')
SRC = ROOT / '实验/按字生成-T22-001'
DATA = ROOT / '实验/按字对齐-T22-7f3aC9-provenance/aligned-v2-provenance.pt'
sys.path.insert(0, str(SRC))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(cond, msg):
    if not cond:
        raise SystemExit('FAIL: ' + msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--history-log', type=Path, default=SRC / 'direct/metrics.jsonl')
    ap.add_argument('--old-ckpt', type=Path, default=SRC / 'direct/text-06000.pt')
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--seed', type=int, default=22201)
    args = ap.parse_args()
    os.umask(0o077)
    require(torch.version.cuda is None, 'CPU-only runtime required')
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)


    # 1. Script hash check: original script must match protocol.json
    proto = json.loads((SRC / 'direct/protocol.json').read_bytes())
    orig_script_hash = digest(SRC / 'train_compare.py')
    require((proto['steps'], proto['seed'], proto['batch'], proto['threads']) == (args.steps, args.seed, 6, 6), 'original schedule/seed/batch/thread mismatch')
    require(orig_script_hash == proto['script_sha256'] == '86a3d41ce05fec79fe81df63b09150f285651838fc78b5b31af8572d2355bbf4', 'original script hash mismatch')
    require(digest(SRC / 'condition_model.py') == proto['model_source_sha256'] == '019fc102fb9bd999c144e78da624bb212cb123a815ea294427035e37e38ca64e', 'condition_model hash mismatch')
    sys.dont_write_bytecode = True
    import train_compare as tc
    from score_compare import r

    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    cache = r.tp.sha256_file(DATA)
    require(cache == '6abc5a86b12748016948f72930e262d745517dc557c33312bf2c3c54745faf22', 'cache hash mismatch')
    cfg = torch.load(DATA, map_location='cpu', weights_only=True)

    # 2. Historical receipt and checkpoint
    old_receipt = json.loads(args.old_ckpt.with_suffix('.json').read_bytes())
    require(old_receipt['step'] == 6000, 'old receipt step mismatch')
    require(old_receipt['sha256'] == digest(args.old_ckpt) == '524450f9498c281038e58fecd078ac3c6ac809dd32465594e70f400a9369975b', 'old checkpoint hash mismatch')
    old_state = torch.load(args.old_ckpt, map_location='cpu', weights_only=True)
    require(old_state['arm'] == 'direct' and old_state['seed'] == args.seed, 'old state arm/seed mismatch')
    require(old_state['cache_sha256'] == cache == '6abc5a86b12748016948f72930e262d745517dc557c33312bf2c3c54745faf22', 'cache hash mismatch')
    require(old_state['contract'] == cfg['contract'] and old_state['vocab'] == cfg['vocab'], 'contract/vocab mismatch')
    require('schedule_steps' not in old_state, 'old checkpoint unexpectedly has schedule_steps')
    require(set(float(v['step']) for v in old_state['optimizer']['state'].values()) == {6000.0}, 'optimizer step mismatch')
    require(abs(old_state['optimizer']['param_groups'][0]['lr'] - .000195) < 1e-15, 'optimizer lr mismatch')

    # 3. Validate all historical log lines against schedule formula
    log = [json.loads(line) for line in args.history_log.read_text().splitlines() if line.strip()]
    require(len(log) >= 6002, 'history too short')
    require([row['step'] for row in log] == list(range(1, len(log)+1)), 'history step sequence mismatch')
    for row in log:
        s = row['step']
        expected = .0003 * min(1., s/200) * (.3 + .7 * .5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
        require(abs(row['lr'] - expected) <= 2e-16, f'lr schedule mismatch at step {s}')
        require(tc.indices_for(cfg['rows'], s, args.seed, 6) == row['indices'], f'indices mismatch at step {s}')

    # 4. Reproduce step 6001 from original checkpoint
    def lr_at(s):
        return .0003 * min(1., s/200) * (.3 + .7 * .5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))

    model, opt, noise, _ = tc.restore(args.old_ckpt, cfg, cache)
    v6001 = tc.update(model, opt, cfg, 'direct', tc.indices_for(cfg['rows'], 6001, args.seed, 6), lr_at(6001), noise)
    hist6001 = log[6000]
    for key in ('loss', 'acoustic', 'duration', 'gradient_norm', 'lr', 'indices'):
        require(v6001[key] == hist6001[key], f'6001 {key} mismatch')
    require(v6001['loss'] == .3797553777694702 and v6001['lr'] == .0001949725110645951 and v6001['indices'] == [422, 170, 41, 66, 230, 220], '6001 expected values mismatch')

    # Migrate the original state without any numerical computation or optimizer update.
    # This guarantees the parent model, optimizer and RNG bytes remain unchanged.
    new_path = args.out / 'migrated-06000.pt'
    state = dict(old_state, schedule_steps=args.steps)
    r.tp.atomic_torch_save(new_path, state)
    r.tp.atomic_json(new_path.with_suffix('.json'), {'step': 6000, 'sha256': digest(new_path)})
    new_receipt = json.loads(new_path.with_suffix('.json').read_bytes())
    require(new_receipt == {'step': 6000, 'sha256': digest(new_path)}, 'migrated receipt mismatch')
    recovered = torch.load(new_path, map_location='cpu', weights_only=True)
    require(tc.same(state, recovered), 'serialized parent state differs')

    model2, opt2, noise2, state2 = tc.restore(new_path, cfg, cache)
    require(state2['step'] == 6000 and state2['schedule_steps'] == args.steps, 'migrated state mismatch')
    continued = tc.update(model2, opt2, cfg, 'direct', tc.indices_for(cfg['rows'], 6001, args.seed, 6), lr_at(6001), noise2)
    require(v6001 == continued, 'next-update metrics differ')
    require(tc.same(model.state_dict(), model2.state_dict()), 'next model state differs')
    require(tc.same(opt.state_dict(), opt2.state_dict()), 'next optimizer state differs')
    require(torch.equal(noise.get_state(), noise2.get_state()), 'next noise RNG differs')

    # Also exercise the newly migrated checkpoint after an update, independently
    # of the old receipt compatibility path.
    updated = args.out / 'test-06001.pt'
    r.tp.atomic_torch_save(updated, dict(state, step=6001, model=model2.state_dict(),
        optimizer=opt2.state_dict(), noise_rng=noise2.get_state(), torch_rng=torch.get_rng_state()))
    r.tp.atomic_json(updated.with_suffix('.json'), {'step': 6001, 'sha256': digest(updated)})
    v6002 = tc.update(model2, opt2, cfg, 'direct', tc.indices_for(cfg['rows'], 6002, args.seed, 6), lr_at(6002), noise2)
    rng2 = torch.get_rng_state()
    model3, opt3, noise3, _ = tc.restore(updated, cfg, cache)
    repeat = tc.update(model3, opt3, cfg, 'direct', tc.indices_for(cfg['rows'], 6002, args.seed, 6), lr_at(6002), noise3)
    require(v6002 == repeat and tc.same(model2.state_dict(), model3.state_dict())
        and tc.same(opt2.state_dict(), opt3.state_dict()) and torch.equal(noise2.get_state(), noise3.get_state())
        and torch.equal(rng2, torch.get_rng_state()), 'saved next update differs')
    require(all(v6002[k] == log[6001][k] for k in ('loss', 'acoustic', 'gradient_norm', 'lr', 'indices'))
        and abs(v6002['duration'] - log[6001]['duration']) < 1e-8, 'historical 6002 mismatch')

    result = {
        'status': 'ok',
        'original_checkpoint_sha256': digest(args.old_ckpt),
        'migrated_checkpoint_sha256': digest(new_path),
        'migrated_receipt': new_receipt,
        'step6001': v6001,
        'step6002': v6002,
        'parent_state_exact': True,
        'next_update_bitwise_equal': True,
        'threads': torch.get_num_threads(),
        'history_lines_verified': len(log),
        'script_sha256': orig_script_hash,
        'model_source_sha256': digest(SRC / 'condition_model.py'),
        'cache_sha256': cache,
    }
    r.tp.atomic_json(args.out / 'preflight.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
