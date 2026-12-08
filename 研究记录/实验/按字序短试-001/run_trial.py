"""Matched, bounded CPU comparison on the already approved Mandarin split."""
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

os.umask(0o077)
EXP=Path('/data/wsl/语音信息合成/实验')
sys.path.insert(0,str(EXP/'第二步文字接续-PoBen5'))
import run_text as previous
import torch
from monotonic import Config, Model

STEPS=1200
PROBES=('今天我们去北京。','今天我们去上海。','请把门打开。','请把灯打开。')


def prepare(work):
    assert (work/'supplement.exit').read_text().strip()=='0'
    selected=[json.loads(x) for x in (work/'selection-final.jsonl').read_text().splitlines()]
    pool,dev=previous.pick_data()
    accepted=[x for name in ('screen-private.json','supplement-private.json') for x in json.loads((work/name).read_bytes()) if x['status']=='accepted']
    assert len(selected)==len(accepted)==160
    assert [pool[x['pool_position']-1] for x in accepted]==selected
    assert not ({x['source'] for x in selected}&{x['source'] for x in dev})
    for r in selected:
        assert r['music_evidence']=='machine_not_detected' and not any('封存' in r[k] for k in ('audio','source'))
    vocab=previous.TextVocabulary.build(r['text'] for r in selected)
    hub=previous.load_hub(); frames=[]; refs=[]
    try:
        for i,r in enumerate(selected,1):
            tok=torch.tensor(vocab.encode(r['text'])); y=previous.encode(hub,r).half()
            assert len(tok)<=len(y) and len(y)<previous.CAP and previous.UNK_ID not in tok
            frames.append((tok,y))
            if i%32==0: print(f'Prepared {i}/160',flush=True)
        refs=[previous.encode(hub,r,development=True).half() for r in dev]
    finally: hub.close()
    items=torch.cat([y.float() for _,y in frames]); center=items.mean(0); scale=items.std(0,unbiased=False).clamp_min(.01)
    previous.tp.atomic_torch_save(work/'targets.pt',{'selection_sha256':previous.tp.sha256_file(work/'selection-final.jsonl'),
            'vocab':vocab.tokens,'rows':frames,'dev_targets':refs,'center':center,'scale':scale,'contract':previous.old.CONTRACT})
    receipt={'clips':len(frames),'scenes':len({r['source'] for r in selected}),'frames':sum(len(y) for _,y in frames),
             'seconds':sum(r['duration_s'] for r in selected),'sha256':previous.tp.sha256_file(work/'targets.pt'),
             'unknown_probes':[sum(k==previous.UNK_ID for k in vocab.encode(t)) for t in PROBES]}
    previous.tp.atomic_json(work/'targets.json',receipt); print(json.dumps(receipt),flush=True)


def model_for(arm,cfg,vocab):
    if arm=='new':
        return Model(Config(len(vocab)),cfg['center'],cfg['scale'])
    return previous.TextAcousticModel(previous.TextModelConfig(vocab_size=len(vocab),acoustic_dim=768,dim=128,
                          encoder_layers=2,decoder_layers=2,heads=4,ff_dim=384,dropout=.1))


def load_targets(work):
    assert previous.tp.sha256_file(work/'targets.pt')==json.loads((work/'targets.json').read_text())['sha256']
    cfg=torch.load(work/'targets.pt',map_location='cpu',weights_only=True)
    assert cfg['contract']==previous.old.CONTRACT and len(cfg['rows'])==160
    assert cfg['selection_sha256']==previous.tp.sha256_file(work/'selection-final.jsonl')
    return cfg


def save(run,net,optim,rng,next_step,arm,cfg,vocab):
    ck=run/f'text-{next_step:04}.pt'
    previous.tp.atomic_torch_save(ck,{'arm':arm,'step':next_step,'state':net.state_dict(),
        'optimizer':optim.state_dict(),'rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'config':asdict(net.config),
        'vocab':vocab.tokens,'contract':previous.old.CONTRACT,'selection_sha256':cfg['selection_sha256']})
    previous.tp.atomic_json(ck.with_suffix('.json'),{'step':next_step,'sha256':previous.tp.sha256_file(ck)})
    return ck


def restore(ck,arm,cfg,vocab):
    receipt=json.loads(ck.with_suffix('.json').read_bytes()); assert receipt['sha256']==previous.tp.sha256_file(ck)
    saved=torch.load(ck,map_location='cpu',weights_only=True)
    assert saved['selection_sha256']==cfg['selection_sha256'] and saved['arm']==arm and saved['step']==receipt['step']
    assert saved['contract']==previous.old.CONTRACT and saved['vocab']==vocab.tokens
    net=model_for(arm,cfg,vocab).eval(); assert asdict(net.config)==saved['config']
    net.load_state_dict(saved['state'],strict=True)
    return net


@torch.inference_mode()
def predict(net,arm,text,vocab):
    tokens=torch.tensor([vocab.encode(text)]); lengths=torch.tensor([tokens.shape[1]])
    if arm=='new':
        y,n,hit,dur=net.generate(tokens,lengths,previous.CAP)
        timing=dur[0].tolist(); assert len(timing)==tokens.shape[1] and min(timing)>0
        assert min(sum(timing),previous.CAP)==int(n.item())
    else:
        out=net.generate(tokens,lengths,max_frames=previous.CAP); y,n,hit=out.features,out.lengths,out.hit_limit; timing=None
    frames=int(n.item())
    assert y.shape==(1,frames,768) and 1<=frames<=previous.CAP and bool(torch.isfinite(y).all())
    return y,frames,{'unknown':int((tokens==previous.UNK_ID).sum()),'hit_limit':bool(hit.item()),'predicted_durations':timing}


@torch.inference_mode()
def render(run, net, arm, cfg, vocab, ck, smoke):
    dec,voc=previous.load_voc_and_decoder(); out=run/'audio'; out.mkdir(mode=0o700)
    if smoke:
        text=json.loads((run.parent/'selection-final.jsonl').read_text().splitlines()[0])['text']
        a=predict(net,arm,text,vocab); b=predict(restore(ck,arm,cfg,vocab),arm,text,vocab)
        assert torch.equal(a[0],b[0]) and a[1:]==b[1:]
        meta=previous.render(dec,voc,a[0],a[1],out/'smoke.wav')|a[2]
        previous.tp.atomic_json(run/'smoke.json',meta)
        return
    dev=previous.manifest(previous.old.DEV)
    scene={s:str(i) for i,s in enumerate(sorted({r['source'] for r in dev}),1)}
    cases=[(f'{i:04}','dev',scene[r['source']],r['text']) for i,r in enumerate(dev,1)]
    cases += [(f'new-{i}','new','new',text) for i,text in enumerate(previous.NEW,1)]
    cases += [(f'probe-{i}','probe','probe',text) for i,text in enumerate(PROBES,1)]
    records=[]
    for i,(case,kind,source,text) in enumerate(cases):
        y,n,extra=predict(net,arm,text,vocab)
        arms={'prediction':previous.render(dec,voc,y,n,out/f'{case}-prediction.wav')|extra}
        if arm=='new' and kind=='dev':
            real=cfg['dev_targets'][i].float().unsqueeze(0)
            arms['real_features']=previous.render(dec,voc,real,real.size(1),out/f'{case}-real-features.wav')
        records.append({'id':case,'kind':kind,'scene':source,'text':text,'tracks':arms})
    previous.tp.atomic_json(run/'generation.json',{'checkpoint':ck.name,'rows':records,'sha256':previous.tp.sha256_file(ck)})


def train(work,arm):
    cfg=load_targets(work); vocab=previous.TextVocabulary(cfg['vocab']); data=cfg['rows']; net=model_for('new' if arm=='smoke' else arm,cfg,vocab)
    smoke=arm=='smoke'; variant='new' if smoke else arm
    run=work/arm; run.mkdir(mode=0o700); t=time.monotonic(); progress={'status':'failed','step':0}
    try:
        start_weight=next(net.parameters()).detach().clone()
        opt=torch.optim.AdamW(net.parameters(),lr=previous.INIT_LR,weight_decay=.01)
        rng=random.Random(previous.SEED)
        with (run/'metrics.jsonl').open('x') as log:
            for step in range(1,9 if smoke else STEPS+1):
                if smoke: ids=[0,1,2]
                else:
                    n=len(data[rng.randrange(len(data))][1]); ids=sorted(rng.sample(range(len(data)),36),key=lambda i:abs(len(data[i][1])-n))[:previous.BATCH]
                lr=previous.INIT_LR*(step/120 if step<=120 else .15+.85*.5*(1+math.cos(math.pi*(step-120)/(STEPS-120)))) if not smoke else previous.INIT_LR
                opt.param_groups[0]['lr']=lr; opt.zero_grad(set_to_none=True); params=previous.batch(data,ids)
                if variant=='new':
                    loss,feature,aux,dur=net(*params)
                    assert torch.equal(dur.sum(1),params[3])
                    minfrac=float((dur==1).sum()/params[1].sum())
                else:
                    out=net(*params); loss,feature,aux=out.loss,out.acoustic_loss,out.stop_loss; minfrac=None
                assert bool(torch.isfinite(loss)); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True); opt.step()
                progress['step']=step
                row={'step':step,'loss':float(loss.detach()),'acoustic':float(feature.detach()),'aux':float(aux.detach()),'indices':ids,'minimum_frame_fraction':minfrac}
                log.write(json.dumps(row,allow_nan=False)+'\n'); log.flush()
                if step==1 or step%200==0 or smoke and step==8: print(json.dumps(row),flush=True)
                if step%400==0 or smoke and step==8: ck=save(run,net,opt,rng,step,variant,cfg,vocab)
        assert not torch.equal(start_weight,next(net.parameters()))
        net=restore(ck,variant,cfg,vocab)
        render(run,net,variant,cfg,vocab,ck,smoke)
        progress['status']='completed'
    finally:
        progress['seconds']=time.monotonic()-t
        previous.tp.atomic_json(run/'exit.json',progress)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('phase',choices=('prepare','smoke','old','new')); p.add_argument('work',type=Path)
    a=p.parse_args(); work=a.work.resolve(strict=True)
    assert torch.version.cuda is None
    torch.set_num_threads(6); torch.set_num_interop_threads(1); torch.manual_seed(0)
    if a.phase=='prepare': prepare(work)
    else: train(work,a.phase)
