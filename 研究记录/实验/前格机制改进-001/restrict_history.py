"""Change only training history: zero the true-frame input to remove the shortcut."""
import argparse
import json
from pathlib import Path
import random
import time

from common import ROOT,c,context,previous,private_dir,read_json,torch,write_json
from frame_history import FrameHistory,loss_for
from run_trial import model_for
from ladder import evaluate,rate

EXPANDED=ROOT/'实验/字音扩量-task21-ncZLmW'
SOURCE=ROOT/'实验/四句学习-task21-5XOuOS/history/text-10000.pt'
SOURCE_SHA='7df5c2e0699fe5ed539002efbacaeb01bc542c4ea9761e4a057f1b7d2d76123b'
STEPS=10000
SEED=21330


class RestrictedHistory(FrameHistory):
    def __init__(self,base,restrict=False):
        super().__init__(base);self.restrict=restrict

    def _teacher(self,h,proto,durations,limit,target):
        # The only training difference: previous target is all zeros.
        # Generation remains the same model with generated previous frames.
        previous_target=torch.zeros_like(target) if self.restrict else target
        return super()._teacher(h,proto,durations,limit,previous_target)


def load_cfg():
    small,_,_=context()
    audit=read_json(EXPANDED/'prepared.json')
    assert c.file_sha256(EXPANDED/'targets.pt')==audit['cache_sha256']
    cfg=torch.load(EXPANDED/'targets.pt',map_location='cpu',weights_only=True)
    assert cfg['contract']==small['contract']
    return cfg,previous.TextVocabulary(cfg['vocab']),read_json(EXPANDED/'allocation.json')['counts'],read_json(EXPANDED/'eval-private.json')


def main(work,arm,smoke):
    work=private_dir(work);cfg,vocab,alloc,rows=load_cfg()
    assert c.file_sha256(SOURCE)==SOURCE_SHA
    source=torch.load(SOURCE,map_location='cpu',weights_only=True)
    torch.manual_seed(SEED)
    model=RestrictedHistory(model_for('new',cfg,vocab),restrict=arm=='restricted')
    model.load_state_dict(source['state'],strict=True)
    run=work/(('smoke-' if smoke else '')+arm);run.mkdir(mode=0o700)
    rng=random.Random(SEED)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=previous.INIT_LR,weight_decay=.01)
    write_json(run/'protocol.json',{'seed':SEED,'steps':STEPS,'arm':arm,'source':SOURCE_SHA,
        'cache_sha256':c.file_sha256(EXPANDED/'targets.pt'),'allocation_sha256':c.file_sha256(EXPANDED/'allocation.json'),
        'previous_target_zeroed':arm=='restricted','same_generated_previous':True,'smoke':smoke})
    progress={'status':'failed','step':0};start=time.monotonic();used=set()
    try:
        with (run/'metrics.jsonl').open('x') as log:
            for step in range(1,(8 if smoke else STEPS)+1):
                model.train();data=cfg['rows'];n=len(data[rng.randrange(len(data))][1])
                ids=sorted(rng.sample(range(len(data)),36),key=lambda i:abs(len(data[i][1])-n))[:6]
                used.update(ids);opt.param_groups[0]['lr']=rate(step);opt.zero_grad(set_to_none=True)
                loss,metrics,_=loss_for(model,previous.batch(data,ids),ids,alloc,vocab,True)
                assert torch.isfinite(loss);loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();progress['step']=step
                log.write(json.dumps({'step':step,'indices':ids,'lr':rate(step),'loss':float(loss.detach()),'grad':float(grad),**metrics})+'\n')
                if step%2000==0 or smoke and step==8:
                    log.flush();file=run/f'text-{step:05}.pt'
                    previous.tp.atomic_torch_save(file,{'state':model.state_dict(),'optimizer':opt.state_dict(),'step':step,'batch_rng':rng.getstate(),'torch_rng':torch.get_rng_state()})
                    write_json(file.with_suffix('.json'),{'step':step,'sha256':c.file_sha256(file)})
        loaded=RestrictedHistory(model_for('new',cfg,vocab),restrict=arm=='restricted')
        loaded.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['state'],strict=True)
        assert all(torch.equal(x,loaded.state_dict()[k]) for k,x in model.state_dict().items())
        if smoke:
            from common import predict
            y,n,meta=predict(loaded.eval(),'new',rows[0]['text'],vocab)
            assert y.size(1)==n and torch.isfinite(y).all()
        else:
            assert len(used)==1536
            from common import asr_from_pilot
            dec,voc=previous.load_voc_and_decoder();asr,pin=asr_from_pilot()
            evaluate(run,STEPS,loaded.eval(),vocab,rows,dec,voc,asr,pin,{'sha256':c.file_sha256(file)})
        progress['status']='smoke_completed' if smoke else 'completed'
    finally:
        progress['seconds']=time.monotonic()-start;write_json(run/'exit.json',progress)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('arm',choices=['control','restricted']);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    main(a.work,a.arm,a.smoke)
