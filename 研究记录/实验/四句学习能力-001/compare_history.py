"""Matched final-node comparison after the four-sentence learning gate."""
import argparse
import json
from pathlib import Path
import random
import time

from common import (ROOT, c, context, previous, private_dir, read_json, torch, write_json)
from fit_four import save, SHA, INDICES
from run_trial import model_for
from train_pair_study import loss_for
from ladder import evaluate, rate

EXPANDED=ROOT/'实验/字音扩量-task21-ncZLmW'
CACHE_SHA='768589e5bade621810fba5dc20eed7de576ba9cf1ecfd75ecc03efac7148df57'
SEED=21320
STEPS=10000


def inputs():
    small,vocab,parent=context()
    cfg=torch.load(EXPANDED/'targets.pt',map_location='cpu',weights_only=True)
    assert c.file_sha256(EXPANDED/'targets.pt')==CACHE_SHA
    assert cfg['contract']==small['contract']
    words=previous.TextVocabulary(cfg['vocab'])
    source=EXPANDED/'text-00000.pt'
    assert read_json(source.with_suffix('.json'))['sha256']==c.file_sha256(source)
    state=torch.load(source,map_location='cpu',weights_only=True)
    model=model_for('new',cfg,words)
    model.load_state_dict(state['state'],strict=True)
    allocation=read_json(EXPANDED/'allocation.json')['counts']
    assert len(allocation)==len(cfg['rows'])==1536
    return cfg,words,model,allocation,read_json(EXPANDED/'eval-private.json')


def final_score(work,step,model,cfg,vocab,rows,sha):
    from common import asr_from_pilot
    dec,voc=previous.load_voc_and_decoder(); asr,pin=asr_from_pilot()
    result=evaluate(work,step,model.eval(),vocab,rows,dec,voc,asr,pin,{'sha256':sha})
    return result


def seen_to_unseen(work):
    work=private_dir(work)
    cfg,words,base,alloc,rows=inputs()
    import torch as _torch
    small_cfg,small_words=None,None
    # context has already been initialized; read the pinned cache directly.
    from common import PILOT
    small_cfg=torch.load(PILOT/'targets.pt',map_location='cpu',weights_only=True)
    small_words=previous.TextVocabulary(small_cfg['vocab'])
    end=read_json(work/'result.json'); assert end['exit']['gate']
    step=end['nodes'][-1]['step']; file=work/f'text-{step:05}.pt'
    saved=torch.load(file,map_location='cpu',weights_only=True)
    model=model_for('new',small_cfg,small_words)
    model.load_state_dict(saved['state'],strict=True)
    folder=work/'seen-to-unseen';folder.mkdir(mode=0o700)
    final_score(folder,step,model,small_cfg,small_words,rows,c.file_sha256(file))


def main(work,arm,smoke):
    work=private_dir(work)
    cfg,vocab,net,alloc,rows=inputs()
    torch.manual_seed(SEED)
    criterion=loss_for
    if arm=='history':
        from frame_history import FrameHistory, loss_for as history_loss
        net=FrameHistory(net);criterion=history_loss
    name=('smoke-' if smoke else '')+arm
    run=work/name;run.mkdir(mode=0o700)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=previous.INIT_LR,weight_decay=.01)
    rng=random.Random(SEED); trace=[]
    write_json(run/'protocol.json',{'arm':arm,'seed':SEED,'steps':STEPS,'smoke':smoke,'cache_sha256':CACHE_SHA,
                'start':c.file_sha256(EXPANDED/'text-00000.pt'),'allocation_sha256':c.file_sha256(EXPANDED/'allocation.json'),
                'new_optimizer':True,'frame_history':arm=='history'})
    state={'status':'failed','step':0};start=time.monotonic()
    try:
        with (run/'metrics.jsonl').open('x') as stream:
            for step in range(1,(8 if smoke else STEPS)+1):
                net.train();data=cfg['rows'];n=len(data[rng.randrange(len(data))][1])
                ids=sorted(rng.sample(range(len(data)),36),key=lambda i:abs(len(data[i][1])-n))[:6]
                trace.append(ids);opt.param_groups[0]['lr']=rate(step);opt.zero_grad(set_to_none=True)
                loss,parts,_=criterion(net,previous.batch(data,ids),ids,alloc,vocab,True)
                assert torch.isfinite(loss)
                loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
                state['step']=step
                stream.write(json.dumps({'step':step,'indices':ids,'lr':rate(step),'loss':float(loss.detach()),'grad':float(grad),**parts})+'\n')
                if step%2000==0 or smoke and step==8:
                    stream.flush();file=run/f'text-{step:05}.pt'
                    previous.tp.atomic_torch_save(file,{'state':net.state_dict(),'optimizer':opt.state_dict(),'step':step,'rng':rng.getstate(),'torch_rng':torch.get_rng_state()})
                    write_json(file.with_suffix('.json'),{'step':step,'sha256':c.file_sha256(file)})
        loaded=model_for('new',cfg,vocab)
        if arm=='history':
            from frame_history import FrameHistory
            loaded=FrameHistory(loaded)
        loaded.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['state'],strict=True)
        assert all(torch.equal(x,loaded.state_dict()[k]) for k,x in net.state_dict().items())
        with torch.inference_mode():
            # Training fit is diagnostic, not the text-only score.
            diagnostic,parts,_=criterion(loaded.eval(),previous.batch(cfg['rows'],trace[-1]),trace[-1],alloc,vocab,True)
        write_json(run/'teacher-fit.json',{'loss':float(diagnostic),**parts})
        if smoke:
            from common import predict
            with torch.inference_mode():
                y,n,meta=predict(loaded.eval(),'new',rows[0]['text'],vocab)
                assert y.size(1)==n and torch.isfinite(y).all()
        else:
            final_score(run,STEPS,loaded,cfg,vocab,rows,c.file_sha256(file))
        state['status']='smoke_completed' if smoke else 'completed'
    finally:
        state['seconds']=time.monotonic()-start;write_json(run/'exit.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('arm',choices=['control','history','seen']);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    if args.arm=='seen':seen_to_unseen(args.work)
    else:main(args.work,args.arm,args.smoke)
