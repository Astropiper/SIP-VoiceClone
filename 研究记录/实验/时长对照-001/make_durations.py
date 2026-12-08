"""Prepare reviewed-shape Mandarin duration labels with the pinned local aligner."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import unicodedata

import numpy as np
import soundfile as sf
import torch

ROOT = Path('/data/wsl/语音信息合成')
OLD = ROOT/'实验/第二步文字接续-PoBen5'
sys.path.insert(0, str(OLD))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import run_text as prior
from tts.text import tokenize_text
from qwen_asr import Qwen3ForcedAligner

WEIGHT_SHA = '47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7'
REV = 'c7cbfc2048c462b0d63a45797104fc9db3ad62b7'
POOL = OLD/'develop-001/selected.jsonl'
N_TRAIN = 384
PAD = 6400


def han(ch):
    return unicodedata.name(ch, '').startswith('CJK UNIFIED IDEOGRAPH')


def sample(row, development):
    text = unicodedata.normalize('NFKC',row['text'])
    assert all(han(c) or c.isspace() or unicodedata.category(c).startswith('P') for c in text), 'not_han_with_punctuation'
    chars = ''.join(c for c in text if han(c))
    tokens = tokenize_text(text)
    slots = [i for i,t in enumerate(tokens) if t[-1] in '12345' and t[:-1].isalpha()]
    assert 2 <= len(chars) == len(slots), 'token_count'
    where = prior.old.DEV.parent/'case-audio' if development else ROOT/'实验/全库训练数据-001/train-A-all'
    prior.old.verify_audio(row,where)
    wav,sr=sf.read(row['audio'],dtype='float32')
    assert sr == 16000
    frames=1+(len(wav)-400)//320
    assert frames>=len(slots) and not any('封存' in row[k] for k in ('audio','source'))
    return row,wav,chars,slots,len(tokens),frames


def ranges(pred, text, seconds):
    assert ''.join(p.text for p in pred.items)==text and len(pred.items)==len(text), 'aligner_token_mismatch'
    rs=[(float(it.start_time),float(it.end_time)) for it in pred.items]
    assert all(math.isfinite(x) for ab in rs for x in ab), 'non_finite'
    assert all(0 <= l < r <= seconds+.081 and r-l<=1.25 for l,r in rs), 'bad_duration'
    assert all(a[1] <= b[0]+.021 for a,b in zip(rs,rs[1:])), 'backwards'
    assert rs[0][0]<=1.25 and seconds-rs[-1][1]<=1.25, 'long_edge'
    return rs


def counts(s, rs):
    _,_,_,slots,n,frames=s
    start,step = 199.5/16000, .02
    def bound(t): return max(0,min(frames,math.ceil((t-start)/step)))
    result=[0]*n
    marker=0
    if slots[0] and rs[0][0] > 0:
        stop=bound(rs[0][0]); result[slots[0]-1]=stop; marker=stop
    for i,slot in enumerate(slots):
        if i+1<len(slots):
            punct=slots[i+1]>slot+1
            stop=bound(rs[i][1] if punct else (rs[i][1]+rs[i+1][0])/2)
            after=bound(rs[i+1][0]) if punct else stop
            after=max(after,stop)
        else:
            punct=slot+1 < n
            stop=bound(rs[i][1]) if punct else frames
            after=frames
        assert stop > marker, 'no_frame_for_character'
        result[slot]=stop-marker
        if punct:
            result[slot+1]=after-stop
        marker=after
    assert sum(result)==frames, 'non_conserving_frame_count'
    return result


def align_batch(model, items, rejects, development=False):
    records=[]
    for start in range(0,len(items),6):
        pack=[]
        for row in items[start:start+6]:
            try:
                pack.append(sample(row,development))
            except AssertionError as ex:
                rejects[str(ex) or 'invalid_input']+=1
        if not pack:
            continue
        out=model.align([(x[1],16000) for x in pack],[x[2] for x in pack],['Chinese']*len(pack))
        assert len(out)==len(pack),'Alignment omitted rows'
        for s,y in zip(pack,out,strict=True):
            try:
                rs=ranges(y,s[2],len(s[1])/16000)
                records.append(({'row':s[0],'durations':counts(s,rs)},s,rs))
            except AssertionError as ex:
                rejects[str(ex) or 'invalid_timing']+=1
    return records


def shift_check(model, records):
    chosen=records[:8]
    trials=[]
    for i in range(0,len(chosen),4):
        batch=chosen[i:i+4]
        shifted=[np.pad(s[1],(PAD,0)) for _,s,_ in batch]
        shapes=model.align([(w,16000) for w in shifted],[s[2] for _,s,_ in batch],['Chinese']*len(batch))
        for (_,s,orig),new in zip(batch,shapes,strict=True):
            try:
                moved=ranges(new,s[2],(len(s[1])+PAD)/16000)
                changes=[((l+r)-(ol+oR))/2 for (l,r),(ol,oR) in zip(moved,orig,strict=True)]
                err=statistics.median(abs(d-PAD/16000) for d in changes)
            except AssertionError:
                err=None
            trials.append(err)
    return {'test_count':len(trials),'shift_s':PAD/16000,'median_abs_errors_s':trials,
            'within_120ms':sum(x is not None and x<=.120 for x in trials)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    assert torch.version.cuda is None
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    assert prior.tp.sha256_file(args.model/'model.safetensors')==WEIGHT_SHA
    selected,dev=prior.pick_data()
    raw=[json.loads(r) for r in POOL.read_text().splitlines() if r.strip()]
    assert [r['sha256'] for r in selected]==[r['sha256'] for r in raw]
    m=Qwen3ForcedAligner.from_pretrained(str(args.model.resolve(strict=True)),device_map='cpu',dtype=torch.float32,
                                         local_files_only=True)
    rejected=Counter()
    check=align_batch(m,selected[:24],rejected)
    shift=shift_check(m,check)
    dev_reject=Counter()
    dev_labels=align_batch(m,dev,dev_reject,True)
    yes=len(check)>=16 and shift['test_count']==8 and shift['within_120ms']>=6 and len(dev_labels)==9
    audit={'status':'passed' if yes else 'blocked','revision':REV,'weight_sha256':WEIGHT_SHA,'pilot_considered':24,
           'pilot_pass':len(check),'pilot_rejected':dict(rejected),'shift_check':shift,'dev_pass':len(dev_labels),
           'dev_rejected':dict(dev_reject),'input_sha256':prior.tp.sha256_file(POOL),
           'duration_source':'20 ms frame center mapping from frozen aligner; machine verification only'}
    if args.pilot or not yes:
        prior.tp.atomic_json(args.out,audit)
        print(json.dumps(audit),flush=True)
        return 0 if yes else 2
    keep=[r for r,_,_ in check]; remaining=Counter(); considered=24
    for start in range(24,len(selected),24):
        part=selected[start:start+24]; considered+=len(part)
        keep.extend(r for r,_,_ in align_batch(m,part,remaining))
        if considered%96==0 or len(keep)>=N_TRAIN:
            print(f'LABELS {len(keep)}/{N_TRAIN} considered {considered}',flush=True)
        if len(keep)>=N_TRAIN:
            break
    keep=keep[:N_TRAIN]
    audit.update(status='passed' if len(keep)==N_TRAIN else 'blocked',train_considered=considered,
                 train_count=len(keep),train_sources=len({r['row']['source'] for r in keep}),train_rejected=dict(remaining))
    prior.tp.atomic_json(args.out,{'audit':audit,'train':keep,'dev':[r for r,_,_ in dev_labels]})
    print(json.dumps(audit),flush=True)
    return 0 if audit['status']=='passed' else 2


if __name__=='__main__': sys.exit(main())
