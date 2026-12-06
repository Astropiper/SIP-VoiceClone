"""Bounded extra exposure on four fixed utterances; no new model or objective."""
import argparse
from pathlib import Path
import time

from common import (ROOT, PILOT, asr_from_pilot, c, context, predict, previous,
                    private_dir, read_json, recognize, torch, write_json)
from run_trial import model_for
from train_pair_study import loss_for

PRIOR = ROOT/'实验/字音变化-task21-hBr9sV'
CHECKPOINT = PRIOR/'small-21304-candidate/text-1200.pt'
SHA = '46bf314035560c875c0266c5e6c6118092a38a7beb4b5487117fa1384302c008'
INDICES = [1,2,3,6]
MAX_EXTRA = 20000
LR = 6e-5


def load_inputs():
    cfg,vocab,net=context()
    assert c.file_sha256(CHECKPOINT)==SHA
    saved=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    assert saved['step']==1200 and saved['vocab']==vocab.tokens and saved['selection_sha256']==cfg['selection_sha256']
    assert read_json(PRIOR/'small.json')['indices']==INDICES
    net.load_state_dict(saved['state'],strict=True)
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01)
    opt.load_state_dict(saved['optimizer'])
    assert opt.param_groups[0]['lr']==LR
    torch.set_rng_state(saved['torch_rng'])
    allocation=read_json(PRIOR/'small-21304-candidate/allocation.json')['counts']
    assert len(allocation)==len(cfg['rows'])==160
    for i in INDICES:
        assert sum(allocation[i])==len(cfg['rows'][i][1])
    return cfg,vocab,net,opt,allocation


@torch.inference_mode()
def fit_metrics(net,cfg,alloc):
    net.eval(); cases=[]; error=variance=0.; residual_pred=residual_real=0.; dot=pn=rn=0.
    for i in INDICES:
        ids,feat=cfg['rows'][i]; target=(feat.float()-net.center)/net.scale
        h,proto,_=net.encode(ids[None],torch.tensor([len(ids)]))
        pred,n=net.render_frames(h,proto,torch.tensor([alloc[i]]),len(feat)); pred=pred[0]
        assert int(n)==len(feat)
        e=float((pred-target).double().square().sum()); v=float((target-target.mean()).double().square().sum())
        p_res=[]; r_res=[]
        from train_pair_study import pause
        for token,p,r in zip(ids.tolist(),pred.split(alloc[i]),target.split(alloc[i]),strict=True):
            if not pause(cfg['vocab'][token]):
                p_res.append((p-p.mean(0)).double()); r_res.append((r-r.mean(0)).double())
        p=torch.cat(p_res); r=torch.cat(r_res)
        p2=float(p.square().sum()); r2=float(r.square().sum()); cross=float((p*r).sum())
        cases.append({'index':i,'r2':1-e/v,'delta_ratio':(p2/r2)**.5,'delta_cosine':cross/(p2*r2)**.5,
                      'frames':len(feat),'l1':float((pred-target).abs().mean())})
        error+=e; variance+=v; residual_pred+=p2; residual_real+=r2; dot+=cross
    return {'r2':1-error/variance,'delta_ratio':(residual_pred/residual_real)**.5,
            'delta_cosine':dot/(residual_pred*residual_real)**.5,'cases':cases}


def save(work,step,net,opt,cfg,allocation):
    path=work/f'text-{step:05}.pt'
    previous.tp.atomic_torch_save(path,{'step':step,'state':net.state_dict(),'optimizer':opt.state_dict(),
               'torch_rng':torch.get_rng_state(),'vocab':cfg['vocab'],'selection_sha256':cfg['selection_sha256'],
               'allocation_sha256':c.sha256_bytes(str(allocation).encode())})
    write_json(path.with_suffix('.json'),{'step':step,'sha256':c.file_sha256(path)})
    with torch.random.fork_rng(devices=[]):
        restored=model_for('new',cfg,previous.TextVocabulary(cfg['vocab'])).eval()
        restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state'],strict=True)
    assert all(torch.equal(x,restored.state_dict()[k]) for k,x in net.state_dict().items())
    return restored,path


@torch.inference_mode()
def score(work,step,net,cfg,vocab,dec,voc,asr):
    folder=work/f'score-{step:05}'; folder.mkdir(mode=0o700)
    import json
    selected=[json.loads(x) for x in (PILOT/'selection-final.jsonl').read_text().splitlines()]
    tracks=[]
    for i in INDICES:
        y,n,meta=predict(net,'new',selected[i]['text'],vocab)
        assert not meta['unknown']
        tracks.append(previous.render(dec,voc,y,n,folder/f'{i}.wav')|meta)
    try:
        torch.set_num_threads(2); heard=recognize(folder,asr,tracks)
    finally:
        torch.set_num_threads(5)
    public=[]; private=[]
    for i,t,b in zip(INDICES,tracks,heard,strict=True):
        a=c.normalize_text(selected[i]['text'])
        public.append({'index':i,'chars':len(a),**c.edit_counts(a,b),**{k:t[k] for k in ('frames','seconds','hit_limit','sha256')}})
        private.append({'index':i,'ref':a,'heard':b})
    assert sum(x['chars'] for x in public)==58
    write_json(folder/'transcripts-private.json',private)
    result={'step':step,'edits':sum(x['edit_distance'] for x in public),'chars':58,'cases':public,
            'hit_limit':sum(x['hit_limit'] for x in public)}
    write_json(folder/'scores.json',result)
    return result


def main(work,smoke):
    work=private_dir(work)
    if smoke:
        work=work/'smoke'; work.mkdir(mode=0o700)
    cfg,vocab,net,opt,alloc=load_inputs()
    write_json(work/'protocol.json',{'parent':SHA,'indices':INDICES,'lr':LR,'max_extra':MAX_EXTRA,
               'same_optimizer':True,'same_loss':True,'same_allocation':True,'smoke':smoke})
    status={'status':'failed','extra':0}; measurements=[]; start=time.monotonic()
    try:
        if not smoke:
            dec,voc=previous.load_voc_and_decoder(); asr,pin=asr_from_pilot()
        with (work/'metrics.jsonl').open('x') as log:
            import json
            for extra in range(0,(8 if smoke else MAX_EXTRA)+1):
                if extra:
                    net.train(); opt.zero_grad(set_to_none=True)
                    loss,parts,_=loss_for(net,previous.batch(cfg['rows'],INDICES),INDICES,alloc,vocab,True)
                    assert torch.isfinite(loss)
                    loss.backward(); grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True); opt.step()
                    status['extra']=extra
                    log.write(json.dumps({'extra':extra,'lr':opt.param_groups[0]['lr'],'loss':float(loss.detach()),'grad':float(grad),**parts})+'\n')
                if extra==0 or extra%2000==0 or smoke and extra==8:
                    log.flush(); restored,path=save(work,1200+extra,net,opt,cfg,alloc)
                    metrics=fit_metrics(restored,cfg,alloc)
                    if not smoke:
                        text=score(work,1200+extra,restored,cfg,vocab,dec,voc,asr)
                        gate=metrics['r2']>.8 and metrics['delta_ratio']>.7 and text['edits']<10 and not text['hit_limit']
                        record={'step':1200+extra,'extra':extra,'fit':metrics,'text':text,'gate':gate,'checkpoint':c.file_sha256(path)}
                        measurements.append(record); write_json(work/f'node-{extra:05}.json',record)
                        print(record,flush=True)
                        if gate:
                            break
        status['status']='smoke_completed' if smoke else 'completed'
        status['gate']=bool(measurements and measurements[-1]['gate'])
        write_json(work/'result.json',{'exit':status,'nodes':measurements})
    finally:
        status['seconds']=time.monotonic()-start; write_json(work/'exit.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('work',type=Path); p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    main(args.work,args.smoke)
