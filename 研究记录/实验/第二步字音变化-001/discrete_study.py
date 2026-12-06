"""Real-feature roundtrip gate and the per-frame discrete rendering adapter."""
import argparse
from pathlib import Path

import torch.nn.functional as F
from common import (PILOT, SCORES_SHA, asr_from_pilot, c, context, previous,
                    private_dir, read_json, recognize, torch, write_json)

K = 512
SEED = 21345
MAX_EXTRA = 10


def squared_dist(x, centers):
    return x.square().sum(1, keepdim=True)+centers.square().sum(1)-2*(x@centers.T)


@torch.no_grad()
def fit(cfg):
    frames=torch.cat([(x.float()-cfg['center'])/cfg['scale'] for _,x in cfg['rows']])
    gen=torch.Generator().manual_seed(SEED)
    centers=frames[torch.randperm(len(frames),generator=gen)[:K]].clone()
    last=None
    for _ in range(80):
        cls=squared_dist(frames,centers).argmin(1)
        if last is not None and torch.equal(cls,last):
            break
        last=cls
        sizes=torch.bincount(cls,minlength=K); use=sizes>0
        sums=torch.zeros_like(centers).index_add_(0,cls,frames)
        centers[use]=sums[use]/sizes[use,None]
    assert torch.isfinite(centers).all()
    return centers


def oracle_centers(work,cfg):
    gate=read_json(work/'discrete-oracle.json')
    path=work/'codebook.pt'
    assert gate['status']=='completed' and gate['gate_pass'] and gate['extra_edits']<=MAX_EXTRA
    assert c.file_sha256(path)==gate['codebook_sha256'] and gate['selection_sha256']==cfg['selection_sha256']
    return torch.load(path,map_location='cpu',weights_only=True)


@torch.inference_mode()
def oracle(work):
    work=private_dir(work)
    cfg,_,_=context(6)
    centers=fit(cfg)
    path=work/'codebook.pt'; assert not path.exists()
    previous.tp.atomic_torch_save(path,centers)
    archive=read_json(PILOT/'new/generation.json')['rows'][:9]
    assert [r['id'] for r in archive]==[f'{i:04}' for i in range(1,10)] and all(r['kind']=='dev' for r in archive)
    assert c.file_sha256(PILOT/'scores.json')==SCORES_SHA
    history=read_json(PILOT/'scores.json')
    dec,voc=previous.load_voc_and_decoder()
    asr,pin=asr_from_pilot()
    audio=work/'oracle-audio';audio.mkdir(mode=0o700)
    scores=[]; private=[]
    for row,x,prior in zip(archive,cfg['dev_targets'],history['cases'][:9],strict=True):
        torch.set_num_threads(6)
        x=x.float(); case=row['id']; assert prior['id']==case
        normalize=(x-cfg['center'])/cfg['scale']; cls=squared_dist(normalize,centers).argmin(1)
        q=centers[cls]*cfg['scale']+cfg['center']
        real=previous.render(dec,voc,x[None],len(x),audio/f'{case}-real.wav')
        assert real['sha256']==row['tracks']['real_features']['sha256']
        track=previous.render(dec,voc,q[None],len(q),audio/f'{case}-quant.wav')
        torch.set_num_threads(2)
        a,b=recognize(work,asr,[real,track]); ref=c.normalize_text(row['text'])
        ed_a=c.edit_counts(ref,a)['edit_distance']; ed_b=c.edit_counts(ref,b)['edit_distance']
        assert ed_a==prior['tracks']['real_features']['edit_distance']
        scores.append({'id':case,'characters':len(ref),'real':ed_a,'quantized':ed_b})
        private.append({'id':case,'reference':row['text'],'recognitions':[a,b]})
        print(scores[-1],flush=True)
    a=sum(r['real'] for r in scores); b=sum(r['quantized'] for r in scores)
    write_json(work/'oracle-private.json',private)
    write_json(work/'discrete-oracle.json',{'status':'completed','asr':pin,'k':K,'seed':SEED,'selection_sha256':cfg['selection_sha256'],
                'codebook_sha256':c.file_sha256(path),'cases':scores,'total_edits_real':a,'total_edits_quantized':b,'extra_edits':b-a,'gate_pass':b-a<=MAX_EXTRA})


def classification(pred,target,valid,centers):
    cls=squared_dist(target[valid],centers).argmin(1)
    return F.cross_entropy(-squared_dist(pred[valid],centers)/(768*.05),cls)


class DiscreteRenderer:
    """The same text backbone; emit a codebook center per generated frame."""
    def __init__(self,base,centers):
        self.base=base; self.centers=centers; self.center=base.center; self.scale=base.scale
        self.encode=base.encode

    def render_frames(self,h,proto,durations,limit):
        pred,n=self.base.render_frames(h,proto,durations,limit)
        x=self.centers[squared_dist(pred.reshape(-1,768),self.centers).argmin(1)]
        return x.reshape_as(pred),n

    def generate(self,tokens,lengths,cap):
        y,n,hit,durations=self.base.generate(tokens,lengths,cap)
        x=(y-self.center)/self.scale
        q=self.centers[squared_dist(x.reshape(-1,768),self.centers).argmin(1)].reshape_as(x)
        return q*self.scale+self.center,n,hit,durations


def load(run,cfg,vocab):
    from train_pair_study import load as load_continuous
    return DiscreteRenderer(load_continuous(run,cfg,vocab),oracle_centers(run.parent,cfg))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('work',type=Path)
    oracle(p.parse_args().work)
