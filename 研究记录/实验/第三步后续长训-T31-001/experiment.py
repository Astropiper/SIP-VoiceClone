#!/usr/bin/env python3
"""Independent stage-three cached, recoverable, matched long-training experiment.

Requires the pinned offline project runtime recorded in source-identity.json.
No shared trainer or model is modified. Cache tensors stay float32.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler

ROOT = Path('/data/wsl/语音信息合成')
PROJECT = ROOT / '程序/SIP-VoiceClone'
HERE = Path(__file__).resolve().parent
from tts.data import load_clean_waveforms
from tts.hubert import load_hubert
from tts.mel import MelDecoder, MelDecoderConfig, load_vocos, mel_valid_mask
SOFT_DEADLINE = math.inf


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_save(path, obj):
    path = Path(path)
    temporary = path.with_suffix('.partial')
    torch.save(obj, temporary)
    temporary.replace(path)


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def key(row):
    return hashlib.sha256(str(Path(row['audio']).resolve()).encode()).hexdigest()


def module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def source_identity():
    return {str(p): sha(p) for p in (Path(__file__), PROJECT/'tts/hubert.py', PROJECT/'tts/mel.py', PROJECT/'tts/data.py')}


def check_source():
    recorded = json.loads((HERE/'source-identity.json').read_text())
    if recorded != source_identity():
        raise ValueError('Runtime source identity differs from the frozen experiment')


def deadline_check(deadline):
    if time.time() >= deadline:
        raise TimeoutError('Absolute experiment deadline reached')
    if __import__('shutil').disk_usage(HERE).free < 2 * 1024**3:
        raise OSError('Less than 2 GiB experiment disk space remains')


class Features:
    def __init__(self, device):
        self.base = load_hubert(ROOT/'模型/chinese-hubert-base-fce03754', device)
        self.transformer = self.base.model.encoder.transformer
        self.captured = None
        self.handle = self.transformer.layers[5].register_forward_hook(self.capture)

    def capture(self, _module, _inputs, output):
        self.captured = output[0] if isinstance(output, tuple) else output

    @torch.no_grad()
    def __call__(self, wave):
        self.captured = None
        final, lengths = self.base(wave.unsqueeze(0), torch.tensor([len(wave)], device=wave.device))
        middle = self.captured
        if middle is None or middle.shape != final.shape:
            raise ValueError('Missing or misaligned sixth-layer features')
        if not self.transformer.layer_norm_first:
            middle = self.transformer.layer_norm(middle)
        if not torch.isfinite(middle).all():
            raise FloatingPointError('Nonfinite intermediate features')
        return middle[0].cpu(), final[0].cpu(), int(lengths.item())


def cache(args):
    out = args.cache
    out.mkdir(parents=True, exist_ok=True)
    unique = {key(row): row for path in args.manifest for row in rows(path)}
    jobs = sorted(unique.items())[args.shard::args.shards]
    feature = Features(torch.device(args.device))
    extractor = load_vocos().feature_extractor
    start = time.monotonic()
    catalog = []
    for index, (ident, row) in enumerate(jobs, 1):
        deadline_check(args.deadline)
        path = out / (ident + '.pt')
        if path.exists():
            raise FileExistsError(path)
        if sha(row['audio']) != row['sha256']:
            raise ValueError('Source audio checksum mismatch')
        wave, mel_wave = load_clean_waveforms(row['audio'])
        middle, final, length = feature(wave.to(args.device))
        with torch.no_grad():
            mel = extractor(mel_wave.unsqueeze(0))[0].T.contiguous()
        if length != len(final) or not torch.isfinite(mel).all():
            raise ValueError('Invalid cache tensor lengths or values')
        if index <= 3:
            with torch.no_grad():
                direct, direct_lengths = feature.base(wave.unsqueeze(0).to(args.device), torch.tensor([len(wave)]))
            if not torch.equal(final, direct[0].cpu()) or length != int(direct_lengths.item()):
                raise ValueError('Final-layer cache differs from direct extraction')
        payload = {'middle': middle, 'final': final, 'mel': mel, 'source_sha256': row['sha256'],
                   'encoder_id': feature.base.content_id, 'path': row['audio'],
                   'first_frame_seconds': feature.base.first_frame_seconds,
                   'frame_step_seconds': feature.base.frame_step_seconds}
        atomic_save(path, payload)
        catalog.append({'key': ident, 'sha256': sha(path), 'frames': length, 'mel_frames': len(mel)})
        if index % 250 == 0:
            print(json.dumps({'cached': index, 'total': len(jobs), 'elapsed_s': time.monotonic()-start}), flush=True)
    tag = args.catalog_tag or ''
    atomic_json(out / f'catalog-{tag}{args.shard}.json', catalog)
    atomic_json(out / f'exit-{tag}{args.shard}.json', {'status': 'completed', 'clips': len(jobs),
                 'elapsed_s': time.monotonic()-start, 'direct_cache_checks': min(3, len(jobs))})


def load_cache(path, cache_dir):
    catalog = {row['key']: row for p in cache_dir.glob('catalog-*.json') for row in json.loads(p.read_text())}
    result = []
    for row in rows(path):
        deadline_check(SOFT_DEADLINE)
        ident = key(row)
        file = cache_dir/(ident+'.pt')
        if ident not in catalog or sha(file) != catalog[ident]['sha256']:
            raise ValueError('Cache file identity mismatch')
        data = torch.load(file, map_location='cpu', weights_only=True)
        if data['source_sha256'] != row['sha256'] or data['path'] != row['audio']:
            raise ValueError('Cache provenance mismatch')
        result.append(data)
    return result


def batch(data, indices, arm, device):
    selected = [data[i] for i in indices]
    features = [r['final'] if arm == 'final' else torch.cat((r['middle'], r['final']), dim=-1) for r in selected]
    mel = [r['mel'] for r in selected]
    return (pad_sequence(features, batch_first=True).to(device),
            torch.tensor([len(f) for f in features], device=device),
            pad_sequence(mel, batch_first=True).to(device),
            torch.tensor([len(m) for m in mel], device=device))


def predict(model, data, indices, arm, device):
    features, lengths, target, mel_lengths = batch(data, indices, arm, device)
    sample = data[indices[0]]
    prediction = model(features, lengths, mel_lengths, target.shape[1],
                       first_frame_seconds=sample['first_frame_seconds'],
                       frame_step_seconds=sample['frame_step_seconds'])
    mask = mel_valid_mask(mel_lengths, target.shape[1])
    loss = ((prediction-target).abs().mean(-1)*mask).sum()/mask.sum()
    return loss, int(mask.sum()), prediction, target, mel_lengths


@torch.no_grad()
def evaluate(model, data, arm, device):
    model.eval()
    total = frames = 0
    for start in range(0, len(data), 2):
        deadline_check(SOFT_DEADLINE)
        loss, count, *_ = predict(model, data, list(range(start, min(start+2, len(data)))), arm, device)
        total += float(loss)*count
        frames += count
    model.train()
    return total/frames


def lr_at(step, total):
    warmup = max(1, int(total*.05))
    if step < warmup:
        return .0002*(step+1)/warmup
    return .0002*.5*(1+math.cos(math.pi*(step-warmup)/(total-warmup)))


def update(model, opt, data, indices, arm, device, step, total):
    opt.zero_grad(set_to_none=True)
    lr = lr_at(step, total)
    for group in opt.param_groups:
        group['lr'] = lr
    loss, frames, *_ = predict(model, data, indices, arm, device)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite training loss')
    loss.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite gradients')
    opt.step()
    return float(loss.detach()), frames, lr


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a == b


def train(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    training = load_cache(args.train, args.cache)
    valid = load_cache(args.valid, args.cache)
    manifest_rows = rows(args.train)
    if len(manifest_rows) != len(training):
        raise ValueError('Training manifest and cache length differ')
    frames = np.asarray([len(r['mel']) for r in training], dtype=np.int64)
    sources = [r['source'] for r in manifest_rows]
    durations = np.asarray([float(r['duration_s']) for r in manifest_rows])
    edges = np.asarray([1.0, 3.0, 5.0, 8.0, 13.0])
    bins = np.clip(np.searchsorted(edges, durations, side='right') - 1, 0, 3)
    sample_weights = None
    weights_sha = None
    if args.sampler == 'balanced':
        if args.weights is None:
            raise ValueError('balanced sampler requires --weights')
        sampler_plan = json.loads(args.weights.read_text())
        if sampler_plan.get('manifest_sha256') != sha(args.train):
            raise ValueError('Sampler weights belong to a different manifest')
        if sampler_plan.get('keys') != [key(r) for r in manifest_rows]:
            raise ValueError('Sampler weights key order differs from manifest')
        sample_weights = torch.tensor(sampler_plan['weights'], dtype=torch.float64)
        if sample_weights.numel() != len(training) or not torch.isfinite(sample_weights).all() or (sample_weights <= 0).any():
            raise ValueError('Invalid sampler weights')
        weights_sha = sha(args.weights)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    config = MelDecoderConfig(acoustic_dim=768 if args.arm=='final' else 1536, width=256, layers=6)
    model = MelDecoder(config).to(device)
    # Share every shape-compatible parameter despite the larger fusion input.
    torch.manual_seed(args.seed)
    shared = MelDecoder(MelDecoderConfig(acoustic_dim=768, width=256, layers=6))
    common = shared.state_dict()
    state = model.state_dict()
    for name, value in common.items():
        if state[name].shape == value.shape:
            state[name].copy_(value.to(device))
    del shared, common, state
    opt = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.01)
    contract = {'arm': args.arm, 'steps': args.steps, 'seed': args.seed, 'batch_size': 2,
                'sampler': args.sampler, 'weights_sha256': weights_sha,
                'train_sha256': sha(args.train), 'valid_sha256': sha(args.valid),
                'model_config': asdict(config), 'sources': source_identity()}
    atomic_json(out/'protocol.json', dict(contract, deadline=args.deadline))
    step, best = 0, math.inf
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        if saved['contract'] != contract:
            raise ValueError('Resume training contract mismatch')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        step, best = saved['update'], saved['best_loss']
        torch.set_rng_state(saved['rng_cpu'].cpu())
        torch.cuda.set_rng_state(saved['rng_cuda'].cpu(), device)
    started = time.monotonic()
    def payload():
        return {'stage': 'train-mel', 'version': 1, 'model_config': asdict(config), 'model': model.state_dict(),
                'optimizer': opt.state_dict(), 'update': step, 'best_loss': best, 'contract': contract,
                'encoder_sha256': training[0]['encoder_id'], 'arm': args.arm,
                'rng_cpu': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state(device)}
    if args.smoke:
        initial = evaluate(model, training[:2], args.arm, device)
        for step0 in range(2):
            update(model,opt,training,[0,1],args.arm,device,step0,4)
        step = 2
        atomic_save(out/'smoke.pt',payload())
        saved = torch.load(out/'smoke.pt', map_location='cpu', weights_only=True)
        update(model,opt,training,[0,1],args.arm,device,2,4)
        update(model,opt,training,[0,1],args.arm,device,3,4)
        expected = {k:v.clone() for k,v in model.state_dict().items()}
        expected_opt = __import__('copy').deepcopy(opt.state_dict())
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
        update(model,opt,training,[0,1],args.arm,device,2,4)
        update(model,opt,training,[0,1],args.arm,device,3,4)
        if not equal(expected,model.state_dict()) or not equal(expected_opt,opt.state_dict()):
            raise ValueError('Saved/reloaded next update differs')
        final = evaluate(model, training[:2], args.arm, device)
        if final >= initial:
            raise ValueError('Fixed-batch smoke loss did not decrease')
        atomic_json(out/'exit.json',{'status':'completed','initial_loss':initial,'final_loss':final,
                    'restore_next_update_equal':True,'elapsed_s':time.monotonic()-started})
        return
    status = 'failed'
    running_sum = running_frames = 0
    epoch = -1
    try:
        while step < args.steps:
            deadline_check(args.deadline)
            batches_per_epoch = math.ceil(len(training)/2)
            wanted_epoch = step//batches_per_epoch
            if wanted_epoch != epoch:
                epoch = wanted_epoch
                if args.sampler == 'balanced':
                    order = torch.multinomial(sample_weights, len(training), replacement=True,
                                              generator=torch.Generator().manual_seed(args.seed+epoch)).tolist()
                else:
                    order = torch.randperm(len(training), generator=torch.Generator().manual_seed(args.seed+epoch)).tolist()
                batches = list(BatchSampler(order, 2, drop_last=False))
                if epoch == 0:
                    atomic_json(out/'batch-order.json', {'sha256': hashlib.sha256(np.asarray(order,dtype='<i8').tobytes()).hexdigest(),
                                'rows': len(training), 'seed': args.seed, 'sampler': args.sampler,
                                'weights_sha256': weights_sha})
                order_index = np.asarray(order, dtype=np.int64)
                frame_total = int(frames[order_index].sum())
                session_frames = {}
                for row_index in order:
                    source = sources[row_index]
                    session_frames[source] = session_frames.get(source, 0) + int(frames[row_index])
                ranked = sorted(session_frames.values(), reverse=True)
                sampling_record = {'epoch': epoch, 'rows': len(order), 'unique_rows': len(set(order)),
                                   'frames': frame_total,
                                   'frame_share_by_duration': [int(frames[order_index][bins == b].sum()) / frame_total for b in range(4)],
                                   'top1_session_frame_share': ranked[0] / frame_total,
                                   'top10_session_frame_share': sum(ranked[:10]) / frame_total}
                with (out/'sampling.jsonl').open('a') as stream:
                    stream.write(json.dumps(sampling_record) + '\n')
                if epoch == 0:
                    atomic_json(out/'sampling-report.json', sampling_record)
            indices = batches[step % batches_per_epoch]
            loss, count, lr = update(model,opt,training,indices,args.arm,device,step,args.steps)
            step += 1
            running_sum += loss*count; running_frames += count
            if step % 250 == 0 or step == args.steps:
                record={'split':'train','update':step,'loss':running_sum/running_frames,'lr':lr,
                        'elapsed_s':time.monotonic()-started}
                with (out/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record)+'\n')
                print(json.dumps(record),flush=True)
                running_sum = running_frames = 0
            if step % 5000 == 0 or step == args.steps:
                val = evaluate(model,valid,args.arm,device)
                if not math.isfinite(val):
                    raise FloatingPointError('Nonfinite validation')
                improved = val < best
                if improved:
                    best = val; atomic_save(out/'best.pt',payload())
                atomic_save(out/'last.pt',payload())
                if step in (50000, 100000):
                    atomic_save(out/f'checkpoint-{step}.pt',payload())
                record={'split':'validation','update':step,'loss':val,'best_checkpoint':improved}
                with (out/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record)+'\n')
                print(json.dumps(record),flush=True)
            if args.stop_at is not None and step >= args.stop_at:
                status = 'stage_completed'
                atomic_save(out/'last.pt',payload())
                break
        if step == args.steps and status == 'failed':
            status = 'completed'
    except TimeoutError:
        status = 'deadline_stopped'
        atomic_save(out/'last.pt',payload())
    finally:
        atomic_json(out/'exit.json',{'status':status,
                    'update':step,'target':args.steps,'best_loss':best if math.isfinite(best) else None,
                    'elapsed_s':time.monotonic()-started})


def score(args):
    args.out.mkdir(parents=True, exist_ok=False)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    arm = ck.get('arm','final')
    device=torch.device(args.device)
    model=MelDecoder(MelDecoderConfig(**ck['model_config'])).to(device).eval()
    model.load_state_dict(ck['model'])
    data = load_cache(args.manifest[0], args.cache)
    manifest = rows(args.manifest[0])
    if not data or ck['encoder_sha256'] != data[0]['encoder_id']:
        raise ValueError('Scored checkpoint belongs to a different frozen encoder')
    expected_dim = 768 if arm == 'final' else 1536
    if ck['model_config']['acoustic_dim'] != expected_dim:
        raise ValueError('Scored checkpoint feature-layer contract differs')
    vocoder = load_vocos() if args.render else None
    records=[]
    for i, row in enumerate(manifest):
        deadline_check(args.deadline)
        with torch.no_grad():
            loss, frames, prediction, target, lengths = predict(model,data,[i],arm,device)
        record={'source':row['source'],'key':key(row),'duration_s':row['duration_s'],
                'mel_l1':float(loss),'mel_frames':frames}
        if args.render:
            import soundfile as sf
            from scipy.signal import resample_poly
            spec = module(HERE/'spectral.py')
            pause = spec
            wave,_ = load_clean_waveforms(row['audio'])
            original=resample_poly(wave.numpy(),3,2)
            with torch.no_grad():
                predicted=vocoder.decode(prediction.transpose(1,2).cpu())[0].numpy()
                reference=vocoder.decode(target.transpose(1,2).cpu())[0].numpy()
            usable=min(len(original),len(reference),len(predicted))
            tracks={'original':original[:usable], 'reference':reference[:usable], 'prediction':predicted[:usable]}
            mask=spec.active_mask(tracks['original'])
            stats={}
            rms={name:pause.rms_frames(w) for name,w in tracks.items()}
            original_db=20*np.log10(np.maximum(rms['original'],1e-20))
            pmask=pause.runs(original_db<=-45,5)
            smask=pause.runs(original_db>=max(np.percentile(original_db,80)-20,-50),5)
            for name,w in tracks.items():
                if not np.isfinite(w).all():
                    raise ValueError('Nonfinite rendered audio')
                sf.write(args.out/(key(row)+'-'+name+'.wav'),w,24000,subtype='PCM_16')
                mag=spec.stft_mag(w)
                stats[name]={'band_props':spec.band_props(mag,mask),
                             'variation':spec.temporal_variation(mag,mask,(300,8000)),
                             'variation_2_4k':spec.temporal_variation(mag,mask,(2000,4000))}
                if pmask.sum()>=3 and smask.sum()>=3:
                    stats[name]['pause_rel_db']=float(10*np.log10(max(np.mean(rms[name][pmask]**2),1e-30)/max(np.mean(rms[name][smask]**2),1e-30)))
            record['audio_stats']=stats
        records.append(record)
    frames=sum(r['mel_frames'] for r in records)
    atomic_json(args.out/'metrics.json',records)
    summary={'checkpoint':str(args.checkpoint),'checkpoint_sha256':sha(args.checkpoint),
             'update':ck['update'],'arm':arm,'clips':len(records),
             'frame_weighted_mel_l1':sum(r['mel_l1']*r['mel_frames'] for r in records)/frames,
             'manifest_sha256':sha(args.manifest[0])}
    if args.render:
        stats=[r['audio_stats'] for r in records]
        summary['variation_ratio_median']=float(np.median([r['prediction']['variation']/r['reference']['variation'] for r in stats]))
        summary['band_2_4k_delta_db_median']=float(np.median([10*np.log10(max(r['prediction']['band_props']['2000-4000'],1e-20)/max(r['reference']['band_props']['2000-4000'],1e-20)) for r in stats]))
        summary['pause_delta_db_median']=float(np.median([r['prediction']['pause_rel_db']-r['reference']['pause_rel_db'] for r in stats if 'pause_rel_db' in r['prediction']]))
    atomic_json(args.out/'summary.json',summary)
    print(json.dumps(summary),flush=True)


def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('cache','train','score','identity'))
    parser.add_argument('--cache',type=Path,default=HERE/'cache')
    parser.add_argument('--manifest',type=Path,action='append',default=[])
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--train',type=Path)
    parser.add_argument('--valid',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--arm',choices=('final','fusion'),default='final')
    parser.add_argument('--steps',type=int,default=100000)
    parser.add_argument('--stop-at',type=int)
    parser.add_argument('--seed',type=int,default=29)
    parser.add_argument('--sampler',choices=('natural','balanced'),default='natural')
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--catalog-tag',default='')
    parser.add_argument('--render',action='store_true')
    args=parser.parse_args()
    global SOFT_DEADLINE
    SOFT_DEADLINE = args.deadline
    if args.mode=='identity':
        atomic_json(HERE/'source-identity.json',source_identity())
        return
    check_source()
    globals()[args.mode](args)


if __name__=='__main__':
    main()
