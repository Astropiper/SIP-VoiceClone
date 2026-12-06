"""Alternative-data experiment: same retained weights, fresh identical optimizers.

Only run after the fixed development comparison justifies data expansion.
The original direct trainer's numerical update and sampling are reused unchanged.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.dont_write_bytecode = True
ROOT = Path('/data/wsl/语音信息合成')
SOURCE = ROOT / '实验/按字生成-T22-001'
PARENT_DATA = ROOT / '实验/按字对齐-T22-7f3aC9-provenance/aligned-v2-provenance.pt'
DATA_SHA = '6abc5a86b12748016948f72930e262d745517dc557c33312bf2c3c54745faf22'
RUN = ROOT / '实验/新二续练-T23-001'
sys.path.insert(0, str(SOURCE))
import train_compare as t
import torch

SEED = 23002
STEPS = 6000


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save(path, model, opt, noise, data, data_hash, step, parent_hash, active_ids):
    t.r.tp.atomic_torch_save(path, {
        'model': model.state_dict(), 'optimizer': opt.state_dict(),
        'noise_rng': noise.get_state(), 'torch_rng': torch.get_rng_state(),
        'step': step, 'arm': 'direct', 'config': asdict(model.config),
        'vocab': data['vocab'], 'contract': data['contract'],
        'cache_sha256': data_hash, 'seed': SEED, 'schedule_steps': STEPS,
        'parent_sha256': parent_hash, 'mode': 'fresh_optimizer_data_comparison',
        'active_token_ids': active_ids,
    })
    t.r.tp.atomic_json(path.with_suffix('.json'), {'step': step, 'sha256': t.digest(path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--deadline', type=float, required=True, help='Unix epoch seconds, shared outer deadline')
    parser.add_argument('--smoke', action='store_true', help='two real updates and a recoverable checkpoint only')
    args = parser.parse_args()
    os.umask(0o077)
    require(torch.version.cuda is None, 'CPU-only runtime required')
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    require(args.out.resolve().is_relative_to(RUN), 'out must be inside private run')
    require(time.time() < args.deadline, 'deadline expired')
    require(t.digest(SOURCE/'train_compare.py') == '86a3d41ce05fec79fe81df63b09150f285651838fc78b5b31af8572d2355bbf4', 'original trainer changed')
    require(t.digest(SOURCE/'condition_model.py') == '019fc102fb9bd999c144e78da624bb212cb123a815ea294427035e37e38ca64e', 'model source changed')
    require(t.digest(PARENT_DATA) == DATA_SHA, 'parent cache changed')
    base = torch.load(PARENT_DATA, map_location='cpu', weights_only=True)
    data_hash = t.digest(args.data)
    data = base if data_hash == DATA_SHA else torch.load(args.data, map_location='cpu', weights_only=True)
    require(len(base['rows']) == 507, 'bad base row count')
    old_vocab, vocab = base['vocab'], data['vocab']
    require(data['contract'] == base['contract'] and vocab[:len(old_vocab)] == old_vocab and len(set(vocab)) == len(vocab), 'feature or parent vocabulary changed')
    require(torch.equal(data['center'], base['center']) and torch.equal(data['scale'], base['scale']), 'normalization changed')
    require(data['training_source_sha256'] == base['training_source_sha256'], 'training provenance changed')
    require(t.same(data['rows'][:507], base['rows']), 'original rows changed')
    require(all(data['source_hashes'].get(k) == v for k,v in base['source_hashes'].items()), 'original source hashes changed')
    n = len(data['rows'])
    require(n == 507 or 1000 <= n <= 1500, 'ineligible data size')
    require(len({row['id'] for row in data['rows']}) == n, 'duplicate row ID')
    require(len(data['source_hashes']) == n and len(set(data['source_hashes'].values())) == n, 'duplicate or missing source hash')
    for row in data['rows']:
        require(row['tokens'].ndim == 1 and len(row['tokens']) == len(row['durations']) and int(row['durations'].sum()) == len(row['features']), 'bad alignment')
        require(bool((row['durations'] > 0).all()) and bool((row['tokens'] >= 2).all()) and bool((row['tokens'] < len(data['vocab'])).all()), 'bad duration or token')
    active_ids = sorted({int(i) for row in data['rows'] for i in row['tokens'].tolist()})
    model, _, _, state = t.restore(args.parent, base, DATA_SHA)
    require(state['arm'] == 'direct' and state['step'] in (6000, 8000, 10000, 12000), 'bad retained parent')
    parent_hash = t.digest(args.parent)
    torch.manual_seed(SEED)
    if vocab != old_vocab:
        expanded_model = t.Model(replace(model.config, vocab_size=len(vocab)), data['center'], data['scale'])
        weights = model.state_dict()
        embedding = expanded_model.embedding.weight.detach().clone()
        embedding[:len(old_vocab)].copy_(weights['embedding.weight'])
        weights['embedding.weight'] = embedding
        expanded_model.load_state_dict(weights, strict=True)
        model = expanded_model
    torch.manual_seed(SEED)
    noise = torch.Generator().manual_seed(SEED+1)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    t.r.tp.atomic_json(args.out/'protocol.json', {'mode': 'fresh_optimizer_data_comparison', 'parent_sha256': parent_hash, 'parent_step': state['step'],
        'data_sha256': data_hash, 'rows': n, 'seed': SEED, 'steps': STEPS, 'batch': 6, 'threads': 6, 'deadline': args.deadline,
        'smoke': args.smoke,
        'vocab_size': len(vocab), 'active_tokens': len(active_ids),
        'config': asdict(model.config), 'initial_sha256': hashlib.sha256(b''.join(x.numpy().tobytes() for x in model.state_dict().values())).hexdigest(),
        'script_sha256': t.digest(Path(__file__))})
    started = time.monotonic()
    progress = {'status': 'failed', 'step': 0, 'saved': []}
    try:
        with (args.out/'metrics.jsonl').open('x') as log:
            for step in range(1, (2 if args.smoke else STEPS)+1):
                if time.time() >= args.deadline - 30:
                    progress['status'] = 'budget_stop'
                    break
                indices = t.indices_for(data['rows'], step, SEED, 6)
                lr = .0003*min(1., step/200)*(.3+.7*.5*(1+math.cos(math.pi*step/STEPS)))
                values = t.update(model, opt, data, 'direct', indices, lr, noise)
                progress['step'] = step
                log.write(json.dumps({'step': step, 'seconds': time.monotonic()-started, **values})+'\n')
                log.flush()
                if step % 200 == 0 or step == 1:
                    print(json.dumps({'step': step, 'seconds': time.monotonic()-started, **values}), flush=True)
                if step % 2000 == 0 or (args.smoke and step == 2):
                    path = args.out/f'text-{step:05d}.pt'
                    save(path, model, opt, noise, data, data_hash, step, parent_hash, active_ids)
                    reloaded, restored_opt, restored_noise, receipt = t.restore(path, data, data_hash)
                    require(receipt['schedule_steps']==STEPS and t.same(model.state_dict(), reloaded.state_dict()) and t.same(opt.state_dict(), restored_opt.state_dict()) and torch.equal(noise.get_state(), restored_noise.get_state()), 'checkpoint round-trip mismatch')
                    progress['saved'].append(step)
            else:
                progress['status'] = 'completed'
    except BaseException as exc:
        progress['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        progress['seconds'] = time.monotonic()-started
        t.r.tp.atomic_json(args.out/'exit.json', progress)


if __name__ == '__main__':
    main()
