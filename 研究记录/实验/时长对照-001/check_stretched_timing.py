"""One controlled timing-resolution check: twice length without lowering pitch."""
import json
import os
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch
from torchaudio.functional import phase_vocoder
import make_durations as d


def stretch(wave):
    x=torch.from_numpy(wave.astype(np.float32,copy=False))
    n,hop=512,128
    window=torch.hann_window(n)
    spec=torch.stft(x,n,hop_length=hop,window=window,return_complex=True)
    phase=torch.linspace(0,torch.pi*hop,spec.shape[-2])[...,None]
    data=phase_vocoder(spec,0.5,phase)
    return torch.istft(data,n,hop_length=hop,window=window,length=2*len(wave)).clamp(-1,1).numpy()


class SlowAligner:
    def __init__(self,model):
        self.model=model

    def align(self,audios,text,langs):
        from types import SimpleNamespace
        rows=self.model.align([(stretch(w),sr) for w,sr in audios],text,langs)
        return [SimpleNamespace(items=[SimpleNamespace(text=r.text,start_time=r.start_time/2,end_time=r.end_time/2)
                        for r in row.items]) for row in rows]


def main():
    os.umask(0o077)
    folder=Path(sys.argv[1]); torch.set_num_threads(6); torch.set_num_interop_threads(1)
    weights=folder/'official-aligner'; assert d.prior.tp.sha256_file(weights/'model.safetensors')==d.WEIGHT_SHA
    m=d.Qwen3ForcedAligner.from_pretrained(str(weights),device_map='cpu',dtype=torch.float32,local_files_only=True)
    wrap=SlowAligner(m)
    train,dev=d.prior.pick_data()
    pr,dr=Counter(),Counter()
    pilot=d.align_batch(wrap,train[:24],pr); dd=d.align_batch(wrap,dev,dr,True)
    shift=d.shift_check(wrap,pilot)
    passed=len(pilot)>=16 and len(dd)==9 and shift['test_count']==8 and shift['within_120ms']>=6
    out={'status':'passed' if passed else 'blocked','pilot_pass':len(pilot),'pilot_rejected':dict(pr),
         'dev_pass':len(dd),'dev_rejected':dict(dr),'shift_check':shift,'revision':d.REV,
         'method':'2x phase-vocoder time stretch, remapped timestamps at original speed; identical gates'}
    with (folder/'stretch-pilot.json').open('x') as f: json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(out),flush=True)
    return 0 if passed else 2


if __name__=='__main__': sys.exit(main())
