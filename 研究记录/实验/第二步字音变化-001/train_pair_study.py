"""Isolated, matched stage-two experiment on the fixed 160-row cache."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from common import (PILOT, PARENT_SHA, c, context, previous, private_dir,
                    read_json, torch, write_json)
from run_trial import model_for
import torch.nn.functional as F

TOTAL = 1200


def rate(step):
    return previous.INIT_LR*(step/120 if step <= 120 else .15+.85*.5*(1+math.cos(math.pi*(step-120)/1080)))


def plan_batches(cfg, seed):
    rng = random.Random(seed)
    data = cfg['rows']
    plan = []
    for _ in range(TOTAL):
        n = len(data[rng.randrange(len(data))][1])
        plan.append(sorted(rng.sample(range(len(data)),36),key=lambda i:abs(len(data[i][1])-n))[:previous.BATCH])
    assert {j for ids in plan for j in ids} == set(range(160))
    return plan


def pause(tok):
    return tok in set(",.!?;:'-") or tok == '<space>'


def constrained(scores, pause_flags):
    """Exact ordered segmentation with a soft length cost, not a cut-point label.

    Estimate spoken duration with pauses weighted at one half. Normalize the
    acoustic score to average per-dimension similarity; the duration penalty
    discourages one-frame speech and very long runs but never forbids them.
    """
    t,n = scores.shape
    assert 1 <= n <= t
    expected = t/(sum(.5 if p else 1 for p in pause_flags))
    cum = np.concatenate([np.zeros((1,n)),np.cumsum(scores,axis=0)],axis=0)
    prev = np.full(t+1,-np.inf); prev[0]=0
    back = np.full((n,t+1),-1,dtype=np.int64)
    for j,p in enumerate(pause_flags):
        mean=expected*(.5 if p else 1)
        current=np.full(t+1,-np.inf)
        for end in range(j+1,t-(n-j-1)+1):
            start=np.arange(j,end)
            d=end-start
            # Hinge: no penalty from 0.5x to 2x expected; pauses allow 3x.
            cost=.8*(np.maximum(0,.5*mean-d)**2/mean+np.maximum(0,d-(3 if p else 2)*mean)**2/mean)
            score=prev[start]+cum[end,j]-cum[start,j]-cost
            best=int(np.argmax(score)); current[end]=score[best]; back[j,end]=start[best]
        prev=current
    out=[]; end=t
    for j in range(n-1,-1,-1):
        start=int(back[j,end]); out.append(end-start); end=start
    assert end==0 and min(out)>0 and sum(out)==t
    return list(reversed(out))


@torch.no_grad()
def allocate(parent,cfg,vocab,balanced):
    result=[]
    for ids,feats in cfg['rows']:
        t=len(feats); lens=torch.tensor([len(ids)])
        _,p,_=parent.encode(ids[None],lens)
        y=(feats.float()[None]-parent.center)/parent.scale
        if balanced:
            scores=(2*torch.bmm(y,p.transpose(1,2))-p.square().sum(-1)[:,None,:])[0].numpy()/768
            sizes=constrained(scores,[pause(vocab.tokens[i]) for i in ids.tolist()])
        else:
            sizes=parent.align(p,y,lens,torch.tensor([t]))[0].tolist()
        assert len(sizes)==len(ids) and min(sizes)>0 and sum(sizes)==t
        result.append(sizes)
    return result


def stats(counts,cfg,vocab):
    spoken=[]; pauses=[]; pairs=0; extreme=0
    for sizes,(ids,_) in zip(counts,cfg['rows'],strict=True):
        a,b=[],[]
        for n,i in zip(sizes,ids.tolist(),strict=True):
            (b if pause(vocab.tokens[i]) else a).append(n)
        spoken.extend(a); pauses.extend(b); pairs+=sum(i-1 for i in a)
        extreme+=2*max(sizes)>sum(sizes)
    return {'one_frame_spoken':spoken.count(1)/len(spoken),'one_frame_pause':pauses.count(1)/len(pauses),
            'over_half_clips':extreme,'spoken_pairs':pairs,'spoken_units':len(spoken)}


def loss_for(net,params,ids,alloc,vocab,delta,centers=None):
    tokens,tl,feat,fl=params
    target=(feat-net.center)/net.scale
    h,proto,log_duration=net.encode(tokens,tl)
    dur=torch.zeros_like(tokens)
    for i,j in enumerate(ids):
        dur[i,:len(alloc[j])]=torch.tensor(alloc[j])
    pred,length=net.render_frames(h,proto,dur,feat.shape[1]); assert torch.equal(length,fl)
    fm=torch.arange(feat.shape[1])[None,:]<fl[:,None]
    tm=torch.arange(tokens.shape[1])[None,:]<tl[:,None]
    own_ids=torch.searchsorted(dur.cumsum(1).contiguous(),torch.arange(feat.shape[1]).expand(dur.size(0),-1).contiguous(),right=True).clamp(max=dur.size(1)-1)
    own=proto.gather(1,own_ids.unsqueeze(-1).expand(-1,-1,proto.size(-1)))
    acoustic=F.l1_loss(pred[fm],target[fm]); matching=F.mse_loss(own[fm],target[fm]); timing=F.smooth_l1_loss(log_duration[tm],torch.log1p(dur[tm].float()))
    spoken=torch.tensor([not pause(s) and s not in ('<pad>','<unk>') for s in vocab.tokens])[tokens]
    valid=fm[:,1:] & fm[:,:-1] & (own_ids[:,1:]==own_ids[:,:-1]) & spoken.gather(1,own_ids[:,1:])
    num=int(valid.sum()); change=F.l1_loss(pred.diff(dim=1)[valid],target.diff(dim=1)[valid]) if num else pred.sum()*0
    prediction_loss=acoustic
    if centers is not None:
        from discrete_study import classification
        prediction_loss=classification(pred,target,fm,centers)
    loss=prediction_loss+.2*matching+.5*timing+(change if delta else 0)
    return loss, {'acoustic':float(acoustic.detach()),'prediction':float(prediction_loss.detach()),'match':float(matching.detach()),'duration':float(timing.detach()),'signed_delta':float(change.detach()),'pairs':num,'one_frame_fraction':float((dur==1).sum()/tm.sum())},change


def load(run,cfg,vocab):
    path=run/'text-1200.pt'; receipt=read_json(path.with_suffix('.json'))
    assert c.file_sha256(path)==receipt['sha256'] and receipt['step']==1200
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert saved['step']==1200 and saved['selection_sha256']==cfg['selection_sha256'] and saved['vocab']==vocab.tokens
    model=model_for(saved['kind'],cfg,vocab)
    model.load_state_dict(saved['state'],strict=True)
    return model.eval()


def main(work,route,arm,seed,smoke):
    work=private_dir(work)
    assert route!='legacy' or arm=='control'
    cfg,vocab,parent=context()
    # Fixed allocations derive only from the same archived parent and training cache.
    effective=read_json(work/'small.json')['candidate_route'] if route=='small' else route
    balanced=effective=='timing' and arm=='candidate' or effective=='delta'
    alloc=None if route=='legacy' else allocate(parent,cfg,vocab,balanced)
    plan=plan_batches(cfg,seed) if route!='small' else [read_json(work/'small.json')['indices']]*TOTAL
    kind='old' if route=='legacy' else 'new'
    torch.manual_seed(seed)
    model=model_for(kind,cfg,vocab) if kind=='old' else parent
    model.train()
    delta=effective=='delta' and arm=='candidate'
    centers=None
    if route=='discrete':
        from discrete_study import oracle_centers
        verified=oracle_centers(work,cfg)  # block both arms if the representation loses words
        if arm=='candidate':
            centers=verified
    run=work/(('smoke-' if smoke else '')+f'{route}-{seed}-{arm}')
    run.mkdir(mode=0o700)
    started=time.monotonic(); state={'status':'failed','step':0}
    if alloc is not None:
        write_json(run/'allocation.json',{'balanced':balanced,'counts':alloc,'statistics':stats(alloc,cfg,vocab)})
    write_json(run/'protocol.json',{'parent':None if kind=='old' else PARENT_SHA,'seed':seed,'route':route,'arm':arm,'effective':effective,'kind':kind,'lr':previous.INIT_LR,'delta_weight':int(delta),'selection_sha256':cfg['selection_sha256'],'frozen_alloc':alloc is not None,'batch_sha':c.sha256_bytes(json.dumps(plan).encode()),'smoke':smoke})
    opt=torch.optim.AdamW(model.parameters(),lr=previous.INIT_LR,weight_decay=.01)
    initial=next(model.parameters()).detach().clone()
    try:
        with (run/'metrics.jsonl').open('x') as log:
            for step,ids in enumerate(plan[:8] if smoke else plan,1):
                opt.param_groups[0]['lr']=rate(step); opt.zero_grad(set_to_none=True)
                params=previous.batch(cfg['rows'],ids)
                if kind=='old':
                    output=model(*params); loss=output.loss; metrics={'acoustic':float(output.acoustic_loss.detach())}
                else:
                    loss,metrics,change=loss_for(model,params,ids,alloc,vocab,delta,centers)
                    if delta and step==1:
                        assert metrics['pairs']>0
                        g=torch.autograd.grad(change,model.output.weight,retain_graph=True)[0]
                        metrics['delta_gradient']=float(g.norm()); assert metrics['delta_gradient']>0
                assert torch.isfinite(loss); loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
                state['step']=step
                row={'step':step,'indices':ids,'lr':rate(step),'loss':float(loss.detach()),'gradient_norm':float(grad),**metrics}
                log.write(json.dumps(row,allow_nan=False)+'\n'); log.flush()
                if step%400==0 or smoke and step==8:
                    path=run/f'text-{step:04}.pt'
                    previous.tp.atomic_torch_save(path,{'state':model.state_dict(),'optimizer':opt.state_dict(),'config':asdict(model.config),'step':step,'kind':kind,'route':route,'arm':arm,'seed':seed,'vocab':vocab.tokens,'selection_sha256':cfg['selection_sha256'],'torch_rng':torch.get_rng_state()})
                    write_json(path.with_suffix('.json'),{'step':step,'sha256':c.file_sha256(path)})
                if step==1 or step%200==0 or smoke and step==8: print(row,flush=True)
        assert not torch.equal(initial,next(model.parameters()))
        saved=torch.load(path,map_location='cpu',weights_only=True)
        rebuilt=model_for(kind,cfg,vocab); rebuilt.load_state_dict(saved['state'],strict=True)
        assert all(torch.equal(v,rebuilt.state_dict()[k]) for k,v in model.state_dict().items())
        state['status']='smoke_completed' if smoke else 'completed'
    finally:
        state['seconds']=time.monotonic()-started
        write_json(run/'exit.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('work',type=Path); p.add_argument('route',choices=['timing','delta','discrete','legacy','small']); p.add_argument('arm',choices=['control','candidate']); p.add_argument('seed',type=int); p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    main(args.work,args.route,args.arm,args.seed,args.smoke)
