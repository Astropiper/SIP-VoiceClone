"""One continuous CPU training run, paused for frozen text-only evaluation every 2,000 steps."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import statistics
import time

from common import (asr_from_pilot, c, context, predict, previous, private_dir,
                    read_json, recognize, torch, write_json)
from prepare_ladder import PARENT_SHA, PRIOR
from run_trial import model_for
from train_pair_study import allocate, loss_for, stats

NODES = (0, 2000, 4000, 6000, 8000, 10000)
SEED = 21310


def rate(step):
    return previous.INIT_LR * (step/120 if step <= 120 else
                              .15+.85*.5*(1+math.cos(math.pi*(step-120)/(NODES[-1]-120))))


def initial_model(cfg, vocab, small_cfg, small_vocab):
    parent = PRIOR/'delta-21302-candidate/text-1200.pt'
    assert c.file_sha256(parent) == PARENT_SHA
    saved = torch.load(parent,map_location='cpu',weights_only=True)
    assert (saved['step'],saved['route'],saved['arm'],saved['vocab'],saved['selection_sha256']) == (
            1200,'delta','candidate',small_vocab.tokens,small_cfg['selection_sha256'])
    assert vocab.tokens[:len(small_vocab)] == small_vocab.tokens
    torch.manual_seed(SEED)
    model=model_for('new',cfg,vocab)
    state=saved['state'].copy()
    emb=model.embedding.weight.detach().clone()
    assert len(emb)>len(small_vocab)
    emb[:len(small_vocab)].copy_(state['embedding.weight'])
    state['embedding.weight']=emb
    model.load_state_dict(state,strict=True)
    assert torch.equal(model.embedding.weight[:len(small_vocab)],saved['state']['embedding.weight'])
    legacy=model_for('new',small_cfg,small_vocab).eval()
    legacy.load_state_dict(saved['state'],strict=True)
    with torch.inference_mode():
        for ids,_ in small_cfg['rows'][:4]:
            x=ids[None]; n=torch.tensor([len(ids)])
            a=legacy.generate(x,n,previous.CAP); b=model.eval().generate(x,n,previous.CAP)
            assert all(torch.equal(i,j) for i,j in zip(a,b,strict=True))
    return model


def checkpoint(work,step,model,opt,rng,audit,pair_hash):
    path=work/f'text-{step:05}.pt'; assert not path.exists()
    previous.tp.atomic_torch_save(path,{'step':step,'state':model.state_dict(),'optimizer':opt.state_dict(),
           'batch_rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'config':asdict(model.config),
           'cache_sha256':audit['cache_sha256'],'eval_sha256':audit['eval_sha256'],'allocation_sha256':pair_hash})
    receipt={'step':step,'sha256':c.file_sha256(path)}
    write_json(path.with_suffix('.json'),receipt)
    return receipt


def reload_model(work,step,cfg,vocab,audit,pair_hash):
    path=work/f'text-{step:05}.pt'; receipt=read_json(path.with_suffix('.json'))
    assert receipt == {'step':step,'sha256':c.file_sha256(path)}
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert (saved['step'],saved['cache_sha256'],saved['eval_sha256'],saved['allocation_sha256']) == (
        step,audit['cache_sha256'],audit['eval_sha256'],pair_hash)
    with torch.random.fork_rng(devices=[]):
        model=model_for('new',cfg,vocab).eval()
        assert asdict(model.config)==saved['config']
        model.load_state_dict(saved['state'],strict=True)
    return model


def group(cases):
    return {'edits':sum(r['edit_distance'] for r in cases),'chars':sum(r['chars'] for r in cases),
            'substitutions':sum(r['substitutions'] for r in cases),'deletions':sum(r['deletions'] for r in cases),
            'insertions':sum(r['insertions'] for r in cases),
            'unknown':sum(r['unknown'] for r in cases),'hit_limit':sum(r['hit_limit'] for r in cases),
            'median_seconds':statistics.median(r['seconds'] for r in cases)}


@torch.inference_mode()
def evaluate(work,step,model,vocab,rows,dec,voc,asr,pin,receipt):
    folder=work/f'score-{step:05}'; folder.mkdir(mode=0o700)
    tracks=[]
    for row in rows:
        y,n,meta=predict(model,'new',row['text'],vocab)
        tracks.append(previous.render(dec,voc,y,n,folder/f"{row['id']}.wav")|meta)
    try:
        torch.set_num_threads(2)
        guesses=recognize(folder,asr,tracks)
    finally:
        torch.set_num_threads(5)
    cases=[]; private=[]
    for row,wav,heard in zip(rows,tracks,guesses,strict=True):
        ref=c.normalize_text(row['text']); assert ref
        edit=c.edit_counts(ref,heard)
        scored={k:row[k] for k in ('id','kind','scene')}|edit|{'chars':len(ref)}
        scored.update({k:wav[k] for k in ('seconds','frames','unknown','hit_limit','sha256')})
        if 'swap' in row:
            target,other=row['swap']; scored['swap_success']=target in heard and other not in heard
        cases.append(scored); private.append({'id':row['id'],'ref':ref,'heard':heard})
    by_kind={k:[r for r in cases if r['kind']==k] for k in ('dev','new','probe','covered')}
    dev=by_kind['dev']; scenes=sorted({r['scene'] for r in dev})
    assert len(dev)==9 and sum(x['chars'] for x in dev)==148 and len(scenes)==4
    swapped={k:[all(r['swap_success'] for r in by_kind[k][i:i+2]) for i in (0,2)] for k in ('probe','covered')}
    result={'status':'completed','step':step,'checkpoint':receipt['sha256'],'asr':pin,'cases':cases,
            'dev':group(dev),'scenes':{s:group([x for x in dev if x['scene']==s]) for s in scenes},
            'new':group(by_kind['new']),'swaps':swapped,'all_hits':sum(r['hit_limit'] for r in cases)}
    write_json(folder/'transcripts-private.json',private)
    write_json(folder/'scores.json',result)
    print(json.dumps({k:result[k] for k in ('step','dev','new','swaps','all_hits')},ensure_ascii=False),flush=True)
    return result


def main(work,smoke):
    source=private_dir(work)
    work=source/'smoke' if smoke else source
    if smoke:
        work.mkdir(mode=0o700)
    small_cfg,small_vocab,_=context()
    audit=read_json(source/'prepared.json')
    path=source/'targets.pt'; eval_path=source/'eval-private.json'
    assert c.file_sha256(path)==audit['cache_sha256'] and c.file_sha256(eval_path)==audit['eval_sha256']
    cfg=torch.load(path,map_location='cpu',weights_only=True)
    assert len(cfg['rows'])==audit['clips']>160 and cfg['contract']==small_cfg['contract']
    assert torch.equal(cfg['center'],small_cfg['center']) and torch.equal(cfg['scale'],small_cfg['scale'])
    vocab=previous.TextVocabulary(cfg['vocab']); model=initial_model(cfg,vocab,small_cfg,small_vocab)
    rows=read_json(eval_path)
    if smoke:
        cfg['rows']=cfg['rows'][:12]
    alloc=allocate(model,cfg,vocab,True)
    alloc_path=work/'allocation.json'
    write_json(alloc_path,{'counts':alloc,'statistics':stats(alloc,cfg,vocab)})
    pair_hash=c.file_sha256(alloc_path)
    opt=torch.optim.AdamW(model.parameters(),lr=previous.INIT_LR,weight_decay=.01)
    rng=random.Random(SEED)
    schedule=list(NODES) if not smoke else [0,8]
    write_json(work/'protocol.json',{'seed':SEED,'nodes':schedule,'parent':PARENT_SHA,'fresh_optimizer':True,
          'batch_size':6,'peak_lr':previous.INIT_LR,'warmup':120,'ladder_end':NODES[-1],
          'delta_weight':1,'cache_sha256':audit['cache_sha256'],'eval_sha256':audit['eval_sha256'],
          'allocation_sha256':pair_hash,'torch_threads':5,'smoke':smoke})
    progress={'status':'failed','updates':0,'scored':[]}
    started=time.monotonic(); draws=set()
    try:
        if not smoke:
            dec,voc=previous.load_voc_and_decoder(); asr,pin=asr_from_pilot()
        with (work/'metrics.jsonl').open('x') as log:
            for target in schedule:
                model.train()
                train_start=time.monotonic()
                for step in range(progress['updates']+1,target+1):
                    data=cfg['rows']; anchor=len(data[rng.randrange(len(data))][1]); options=rng.sample(range(len(data)),min(36,len(data)))
                    ids=sorted(options,key=lambda i: abs(len(data[i][1])-anchor))[:6]
                    opt.param_groups[0]['lr']=rate(step); opt.zero_grad(set_to_none=True)
                    loss,parts,_=loss_for(model,previous.batch(data,ids),ids,alloc,vocab,True)
                    assert torch.isfinite(loss) and parts['pairs']>0
                    loss.backward(); grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
                    draws.update(ids)
                    progress['updates']=step
                    log.write(json.dumps({'step':step,'indices':ids,'lr':rate(step),'grad':float(grad),'loss':float(loss.detach()),**parts},allow_nan=False)+'\n')
                    if step%200==0 or step in schedule:
                        log.flush()
                train_seconds=time.monotonic()-train_start
                receipt=checkpoint(work,target,model,opt,rng,audit,pair_hash)
                reloaded=reload_model(work,target,cfg,vocab,audit,pair_hash)
                assert all(torch.equal(v,reloaded.state_dict()[k]) for k,v in model.state_dict().items())
                if smoke:
                    with torch.inference_mode():
                        x,n,_=predict(reloaded,'new',rows[0]['text'],vocab)
                        assert x.size(1)==n and torch.isfinite(x).all()
                else:
                    now=time.monotonic()
                    evaluate(work,target,reloaded,vocab,rows,dec,voc,asr,pin,receipt)
                    progress['scored'].append(target)
                    write_json(work/f'node-{target:05}.json',{'step':target,'unique_clips':len(draws),'train_seconds':train_seconds,
                            'score_seconds':time.monotonic()-now,'checkpoint':receipt['sha256']})
        if smoke:
            start_state=torch.load(work/'text-00000.pt',map_location='cpu',weights_only=True)['state']
            assert not torch.equal(start_state['output.weight'],model.output.weight)
        else:
            assert progress['scored']==list(NODES) and len(draws)==audit['clips']
        progress['status']='smoke_completed' if smoke else 'completed'
        progress['unique_clips']=len(draws)
    finally:
        progress['seconds']=time.monotonic()-started
        write_json(work/'exit.json',progress)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('work',type=Path); p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    main(args.work,args.smoke)
