"""Three reconstruction models trained in lockstep on one device; no production writes."""
import argparse
import copy
import math
import os
from pathlib import Path
import time

import common as c
import torch

LR, WARMUP = 3e-4, 200


def learning_rate(step):
    return LR * (step / WARMUP if step <= WARMUP else .5 * (1 + math.cos(math.pi * (step-WARMUP)/(c.STEPS-WARMUP+1))))


@torch.no_grad()
def prepare(hub, voc, batch, device):
    encoded, lengths = c.encode_layers(hub, batch, device)
    target, ml = c.tp.extract_mel_targets(voc.feature_extractor, batch['mel_waveforms'], batch['mel_waveform_lengths'])
    return encoded, lengths, target.to(device), ml.to(device)


def prediction(model, arm, prepared, hub):
    encoded, lengths, target, ml = prepared
    return c.predict(model, arm, encoded, lengths, ml, target.size(1), hub)


def loss(model, arm, prepared, hub):
    target, ml = prepared[2:]
    valid = c.tp.mel_valid_mask(ml, target.size(1))
    error = (prediction(model, arm, prepared, hub)-target).abs().mean(-1)
    return error.masked_fill(~valid, 0).sum() / valid.sum()


def save(out, step, models, optimizers, schedule, device, protocol, batch_digest):
    path = out / f'checkpoint-{step:05}.pt'
    payload = {'format': c.FORMAT, 'update': step, 'config': c.CONFIG,
               'models': {k: v.state_dict() for k, v in models.items()},
               'optimizers': {k: v.state_dict() for k, v in optimizers.items()},
               'rng': c.tp.rng_state(device), 'schedule': schedule, 'next_index': step,
               'next_lr': learning_rate(step+1) if step<c.STEPS else None, 'batch_digest': batch_digest,
               'protocol': protocol}
    c.tp.atomic_torch_save(path, payload)
    check = torch.load(path, map_location='cpu', weights_only=True)
    c.require(check['update'] == step and set(check['models']) == set(c.ARMS), 'Incomplete checkpoint')
    for arm in c.ARMS:
        c.require(all(torch.isfinite(v).all() for v in check['models'][arm].values()), 'Non-finite saved weights')
    c.tp.atomic_json(path.with_suffix('.json'), {'update':step, 'sha256':c.tp.sha256_file(path), 'bytes':path.stat().st_size})
    return check


def run(out, mode, progress):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    c.require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expected one isolated device')
    device = torch.device('cuda:0')
    audit = c.preflight()
    train = c.tp.CleanDataset(c.tp.read_manifest(c.TRAIN))
    valid = c.tp.CleanDataset(c.tp.read_manifest(c.VALID))
    schedule = c.tp.make_batches(len(train), c.BATCH_SIZE, c.STEPS, c.SEED)
    c.require(len({i for pair in schedule for i in pair}) == 4000, 'Unexpected repeated samples')
    hub = c.make_hub(device)
    try:
        voc = c.tp.load_vocos()
        torch.manual_seed(0)
        init = c.make_decoder().to(device)
        models = {arm: copy.deepcopy(init) for arm in c.ARMS}
        c.require(all(all(torch.equal(v, init.state_dict()[k]) for k,v in m.state_dict().items()) for m in models.values()), 'Unequal initial weights')
        optimizers = {arm: torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=.01) for arm,m in models.items()}
        protocol = {'mode':mode,'config':c.CONFIG,'arms':c.ARM_SLOTS,'seed':c.SEED,'initial_seed':0,'planned_updates':c.STEPS,
                    'batch_size':c.BATCH_SIZE,'max_lr':LR,'warmup':WARMUP,'objective':'masked Mel L1','optimizer':'AdamW',
                    'weight_decay':.01,'schedule_sha256':c.tp.schedule_digest(schedule,c.BATCH_SIZE,c.SEED),
                    'parameters_per_arm':sum(p.numel() for p in init.parameters()), 'inputs':audit,
                    'torch':str(torch.__version__), 'cuda':torch.version.cuda, 'device_name':torch.cuda.get_device_name(device)}
        c.tp.atomic_json(out/'protocol.json', protocol)
        val = prepare(hub,voc,next(c.tp.iter_batches(valid,[[0,1]])),device)
        smoke = mode == 'smoke'
        fixed = next(c.tp.iter_batches(train,schedule[:1])) if smoke else None
        fixed_prepared = prepare(hub,voc,fixed,device) if smoke else None
        steps = 4 if smoke else c.STEPS
        with (out/'metrics.jsonl').open('x') as stream:
            def record(row):
                line=c.tp._json_line(row)
                stream.write(line+'\n')
                stream.flush()
                if row['split']!='train' or row['update']==1 or row['update']%100==0:
                    print(line,flush=True)

            @torch.no_grad()
            def validate(step):
                for model in models.values():
                    model.eval()
                values={a:float(loss(m,a,val,hub)) for a,m in models.items()}
                c.require(all(math.isfinite(v) for v in values.values()), 'Non-finite held-out loss')
                record({'split':'validation', 'update':step, 'loss':values})
                for model in models.values():
                    model.train()
                return values

            progress['initial_validation'] = validate(0)
            batches = [fixed]*steps if smoke else c.tp.iter_batches(train,schedule)
            for step, batch in enumerate(batches,1):
                progress['attempted_update'] = step
                indices = schedule[0 if smoke else step-1]
                digest = c.tp.batch_digest(batch)
                prepared = fixed_prepared if smoke else prepare(hub,voc,batch,device)
                lr, values = learning_rate(step), {}
                for arm in c.ARMS:
                    m, opt = models[arm],optimizers[arm]
                    for group in opt.param_groups:
                        group['lr']=lr
                    opt.zero_grad(set_to_none=True)
                    objective = loss(m,arm,prepared,hub)
                    value=float(objective.detach())
                    c.require(math.isfinite(value), f'{arm} non-finite objective at step {step}')
                    objective.backward()
                    grad=torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=float('inf'), error_if_nonfinite=True)
                    c.require(float(grad)>0, f'{arm} has no update at step {step}')
                    opt.step()
                    values[arm]=value
                progress['update']=step
                record({'split':'train','update':step,'lr':lr,'loss':values,'indices':indices,'batch_digest':digest})
                if step%400==0 or step==steps:
                    progress['last_validation']=validate(step)
                if step in (1600,steps):
                    saved=save(out,step,models,optimizers,schedule,device,protocol,digest)
                    if smoke:
                        for arm,m in models.items():
                            reload=c.make_decoder().to(device).eval()
                            reload.load_state_dict(saved['models'][arm],strict=True)
                            c.require(any(not torch.equal(v,init.state_dict()[key]) for key,v in m.state_dict().items()),
                                      f'{arm}: no weight changed')
                            with torch.no_grad():
                                c.require(torch.equal(prediction(m.eval(),arm,val,hub),prediction(reload,arm,val,hub)),
                                          f'{arm}: reloaded output mismatch')
                        progress['smoke_exact_reload_all_three']=True
            c.require(progress['update']==steps,'Training ended early')
    finally:
        hub.close()


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('smoke','formal'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(mode=0o700)
    started=time.monotonic()
    progress={'status':'failed','mode':args.mode,'update':0}
    try:
        run(args.out,args.mode,progress)
        progress['status']='completed'
    except Exception as exc:
        progress['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        progress['seconds']=time.monotonic()-started
        c.tp.atomic_json(args.out/'exit.json',progress)


if __name__=='__main__':
    main()
