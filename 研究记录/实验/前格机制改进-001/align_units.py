"""Preserve real pronunciation trajectories in an aligned, training-only unit library."""
import argparse
import json
import os
from pathlib import Path
import re
import unicodedata

from common import ROOT,PILOT,c,context,previous,private_dir,read_json,torch,write_json

EXPANDED=ROOT/'实验/字音扩量-task21-ncZLmW'
ALIGNER=Path('/data/wsl/docker-runs/voice_short_c67_c_x6/models/Qwen3-ForcedAligner-0.6B')


def normalize(text):
    from tts.text import _PUNCTUATION,_NUMBER,_number_words
    return _NUMBER.sub(_number_words,unicodedata.normalize('NFKC',text).lower().translate(_PUNCTUATION))


def map_items(text,items):
    from tts.text import tokenize_text
    plain=normalize(text)
    chars=[x for x in plain if '\u4e00'<=x<='\u9fff']
    assert ''.join(x.text for x in items)==''.join(chars)
    assert all(len(x.text)==1 for x in items)
    tokens=tokenize_text(text)
    assert len(tokens)==len(plain)
    mapped=[];j=0;previous_end=0.
    for ch,token in zip(plain,tokens,strict=True):
        if '\u4e00'<=ch<='\u9fff':
            item=items[j];j+=1
            start,end=float(item.start_time),float(item.end_time)
            if start>=previous_end and end>start:
                mapped.append((token,start,end))
            previous_end=max(previous_end,end)
        else:
            assert ch in ',.!?;:\' -' # reject unsupported frontend mapping, don't guess
    return mapped


def main(work,limit):
    work=private_dir(work)
    cfg,vocab,_=context()
    audit=read_json(EXPANDED/'prepared.json');assert c.file_sha256(EXPANDED/'targets.pt')==audit['cache_sha256']
    cfg=torch.load(EXPANDED/'targets.pt',map_location='cpu',weights_only=True)
    corpus=[json.loads(x) for x in (EXPANDED/'training-private.jsonl').read_bytes().splitlines()]
    assert len(corpus)==len(cfg['rows'])==1536
    from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner
    aligner=Qwen3ForcedAligner.from_pretrained(str(ALIGNER),device_map='cpu',dtype=torch.float32)
    units=[];status=[];labels=[]
    for i,row in enumerate(corpus[:limit]):
        assert row['music_evidence']=='machine_not_detected' and '封存' not in row['audio']+row['source']
        result=aligner.align(row['audio'],row['text'],'Chinese')[0]
        try:
            mapped=map_items(row['text'],result.items)
        except (AssertionError,ValueError) as exc:
            status.append({'index':i,'valid':False,'reason':'text_mapping_check_failed'})
            continue
        x=cfg['rows'][i][1].float()
        valid=[]
        for token,start,end in mapped:
            index=torch.arange(len(x)).double()*.02+.01246875
            mask=(index>=start)&(index<end)
            if int(mask.sum())<2:
                continue
            features=x[mask].clone()
            units.append({'token':token,'features':features,'source':i,'start':start,'end':end})
            valid.append((token,start,end))
        status.append({'index':i,'valid':True,'units':len(valid)})
        labels.append({'index':i,'units':valid})
        if (i+1)%16==0:print('aligned',i+1,'units',len(units),flush=True)
    path=work/'library.pt';previous.tp.atomic_torch_save(path,{'units':units,'source_sha256':audit['training_sha256']})
    write_json(work/'unit-labels-private.json',labels)
    write_json(work/'library.json',{'status':'completed','clips_examined':limit,'valid_clips':sum(x['valid'] for x in status),
        'units':len(units),'types':len({x['token'] for x in units}),'library_sha256':c.file_sha256(path),
        'source_sha256':audit['training_sha256'],'alignment_model_sha256':c.file_sha256(ALIGNER/'model.safetensors'),'cases':status})
    print('completed units',len(units),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('--limit',type=int,default=128);a=p.parse_args()
    assert 1<=a.limit<=1536;main(a.work,a.limit)
