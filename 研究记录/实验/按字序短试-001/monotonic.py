"""Text-only acoustic model with monotonic latent durations for the isolated pilot."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch.nn.functional as F


def monotonic_counts(scores):
    """Maximize frame scores subject to visiting each token in order."""
    frames, tokens = scores.shape
    if not (1 <= tokens <= frames and np.isfinite(scores).all()):
        raise ValueError('No finite, nonempty monotonic lattice')
    advance = np.zeros((frames,tokens),dtype=np.bool_)
    value = np.full(tokens,-np.inf,dtype=scores.dtype)
    value[0]=scores[0,0]
    for i in range(1,frames):
        step = np.empty_like(value)
        step[0],step[1:] = -np.inf,value[:-1]
        advance[i] = step > value
        value = np.maximum(step,value)+scores[i]
    index=tokens-1
    counts=np.zeros(tokens,dtype=np.int64)
    for i in range(frames-1,-1,-1):
        counts[index]+=1
        if advance[i,index]: index-=1
    if index!=0 or counts.min()<1 or counts.sum()!=frames:
        raise ValueError('Invalid monotonic backtrace')
    return counts


def mask(lengths, size):
    return torch.arange(size,device=lengths.device)[None,:]<lengths[:,None]


@dataclass(frozen=True)
class Config:
    vocab_size: int
    dimension: int = 128
    acoustic_dim: int = 768


class Model(nn.Module):
    def __init__(self, config, center, scale):
        super().__init__()
        self.config=config
        d=config.dimension
        self.register_buffer('center',center.clone())
        self.register_buffer('scale',scale.clone())
        self.embedding=nn.Embedding(config.vocab_size,d,padding_idx=0)
        self.context=nn.GRU(d,d//2,batch_first=True,bidirectional=True)
        self.text_norm=nn.LayerNorm(d)
        self.prototype=nn.Linear(d,config.acoustic_dim)
        self.duration=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))
        nn.init.zeros_(self.duration[-1].weight)
        nn.init.constant_(self.duration[-1].bias,math.log1p(8))
        self.expand=nn.Linear(d+3,d)
        self.blocks=nn.ModuleList([nn.Conv1d(d,d,5,padding=2),nn.Conv1d(d,d,5,dilation=2,padding=4)])
        self.norms=nn.ModuleList([nn.LayerNorm(d),nn.LayerNorm(d)])
        self.output=nn.Linear(d,config.acoustic_dim)

    def encode(self,tokens,lengths):
        x=self.embedding(tokens)
        h,_=self.context(pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False))
        h,_=pad_packed_sequence(h,batch_first=True,total_length=tokens.shape[1])
        h=self.text_norm(x+h)
        return h,self.prototype(h),self.duration(h).squeeze(-1)

    @torch.no_grad()
    def align(self,prototypes,targets,tl,fl):
        scores=(2*torch.bmm(targets,prototypes.transpose(1,2))-prototypes.square().sum(dim=-1)[:,None,:]).numpy()
        sizes=torch.zeros(prototypes.shape[:2],dtype=torch.long)
        for b,(n,t) in enumerate(zip(tl.tolist(),fl.tolist(),strict=True)):
            sizes[b,:n]=torch.from_numpy(monotonic_counts(scores[b,:t,:n]))
        return sizes

    def render_frames(self,h,centers,durations,limit):
        lengths=durations.sum(1).clamp(max=limit)
        size=int(lengths.max())
        tm=mask(lengths,size)
        ends=durations.cumsum(1).contiguous()
        fr=torch.arange(size).expand(h.shape[0],-1).contiguous()
        pos=torch.searchsorted(ends,fr,right=True).clamp(max=durations.shape[1]-1)
        n=durations.gather(1,pos).clamp_min(1)
        r=(fr-ends.gather(1,pos)+n+0.5)/n
        context=h.gather(1,pos.unsqueeze(-1).expand(-1,-1,h.size(-1)))
        x=self.expand(torch.cat((context,torch.stack((r,torch.sin(math.pi*r),torch.cos(math.pi*r)),dim=-1)),dim=-1))
        for conv,norm in zip(self.blocks,self.norms,strict=True):
            x=x+F.gelu(conv(norm(x).masked_fill(~tm.unsqueeze(-1),0).transpose(1,2)).transpose(1,2))
        proto=centers.gather(1,pos.unsqueeze(-1).expand(-1,-1,centers.size(-1)))
        return (proto+self.output(x)).masked_fill(~tm.unsqueeze(-1),0),lengths

    def forward(self,tokens,tl,features,fl):
        target=(features-self.center)/self.scale
        h,proto,log_duration=self.encode(tokens,tl)
        dur=self.align(proto,target,tl,fl)
        pred,length=self.render_frames(h,proto,dur,features.shape[1])
        assert torch.equal(length,fl)
        fm=mask(fl,features.shape[1]); tm=mask(tl,tokens.shape[1])
        frame_loss=F.l1_loss(pred[fm],target[fm])
        own=proto.gather(1,torch.searchsorted(dur.cumsum(1).contiguous(),torch.arange(features.shape[1]).expand(dur.size(0),-1).contiguous(),right=True).clamp(max=dur.size(1)-1).unsqueeze(-1).expand(-1,-1,proto.size(-1)))
        match=F.mse_loss(own[fm],target[fm])
        time=F.smooth_l1_loss(log_duration[tm],torch.log1p(dur[tm].float()))
        return frame_loss+0.2*match+0.5*time,frame_loss,time,dur

    @torch.no_grad()
    def generate(self,tokens,tl,cap):
        h,proto,log_duration=self.encode(tokens,tl)
        durations=torch.expm1(log_duration.clamp(max=math.log1p(cap+1))).round().long().clamp_min(1)
        durations=durations.masked_fill(~mask(tl,tokens.shape[1]),0)
        x,frame_lengths=self.render_frames(h,proto,durations,cap)
        return x*self.scale+self.center,frame_lengths,durations.sum(1)>=cap,durations
