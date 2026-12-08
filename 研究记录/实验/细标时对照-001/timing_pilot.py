"""Run the same historical 24+9 timing pilot on word/character boundary records."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

import numpy as np
import soundfile as sf

ROOT = Path('/data/wsl/语音信息合成/实验')
sys.path.insert(0, str(ROOT/'时长对照-LZO2bW'))
import make_durations as prior


def store(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def prepare(out):
    train,dev=prior.prior.pick_data()
    assert prior.prior.tp.sha256_file(prior.POOL)=='9401e441e3f12f53169103a40725ca41b71f8316e3b0dc91075c2f80b8f759fc'
    historical=[json.loads(line)['sha256'] for line in prior.POOL.read_text().splitlines() if line.strip()]
    assert historical == [r['sha256'] for r in train]
    out.mkdir(mode=0o700)
    corpus=out/'corpus'; rows=[]
    scene_names={s:f'S{i:02}' for i,s in enumerate(sorted({r['source'] for r in train[:24]+dev}),1)}
    for group, input_rows in [('train',train[:24]),('dev',dev)]:
        for i,row in enumerate(input_rows,1):
            info,wave,chars,slots,n,frames=prior.sample(row,group=='dev')
            scene=scene_names[info['source']]
            for variant in (('base','shift') if group=='train' else ('base',)):
                key=f'{group}-{i:02}'+('-shift' if variant=='shift' else '')
                sub=corpus/(scene+'-shift' if variant=='shift' else scene)
                sub.mkdir(parents=True,exist_ok=True,mode=0o700)
                samples=np.pad(wave,(prior.PAD,0)) if variant=='shift' else wave
                wav=sub/f'{key}.wav'; lab=sub/f'{key}.lab'
                sf.write(wav,samples,16000,subtype='PCM_16')
                lab.write_text(' '.join(chars)+'\n',encoding='utf-8')
                rows.append({'id':key,'group':group,'variant':variant,'scene':scene,'text':chars,
                             'wave':str(wav),'sha256':prior.prior.tp.sha256_file(wav),'source_sha256':info['sha256'],
                             'seconds':len(samples)/16000,'slots':slots,'n':n,'frames':1+(len(samples)-400)//320})
    store(out/'cases.json',rows)
    print(json.dumps({'train':24,'dev':9,'shift':24,'dev_scenes':len({r['source'] for r in dev})}))


def score(cases, raw, out):
    rows=json.loads(cases.read_text()); results=[]; accepted={}; spans_by_id={}
    assert len(rows)==57 and set(raw)<= {r['id'] for r in rows}
    for row in rows:
        key=row['id']; record=raw.get(key,{})
        spans=record.get('spans',[])
        misses=abs(len(row['text'])-len(spans))
        letters=''.join(str(x[2]) for x in spans)
        zero=sum(float(x[0])==float(x[1]) for x in spans)
        meta={'id':key,'group':row['group'],'scene':row['scene'],'variant':row['variant'],
              'expected':len(row['text']),'emitted':len(spans),'count_difference':misses,'identity_match':letters==row['text'],
              'zero_spans':zero}
        try:
            if 'error' in record:
                raise AssertionError(record['error'])
            pred=SimpleNamespace(items=[SimpleNamespace(start_time=a,end_time=b,text=t) for a,b,t in spans])
            rs=prior.ranges(pred,row['text'],row['seconds'])
            spans_by_id[key]=rs
            durations=prior.counts((None,None,None,row['slots'],row['n'],row['frames']),rs)
            assert all(durations[i]>0 for i in row['slots'])
            accepted[key]=True
            meta['status']='usable'
        except AssertionError as e:
            accepted[key]=False; meta['status']='rejected'; meta['reason']=str(e) or 'invalid_pipeline_frames'
        results.append(meta)
    chosen=[r['id'] for r in rows if r['group']=='train' and r['variant']=='base' and accepted[r['id']]][:8]
    all_checks={}
    for id in (r['id'] for r in rows if r['group']=='train' and r['variant']=='base'):
        base,shift=spans_by_id.get(id),spans_by_id.get(id+'-shift')
        error=None if base is None or shift is None else statistics.median(
            abs(((l+r)-(a+b))/2-.4)*1000 for (a,b),(l,r) in zip(base,shift,strict=True))
        all_checks[id]={'id':id,'median_abs_displacement_error_ms':error}
    checks=[all_checks[id] for id in chosen]
    within=sum(c['median_abs_displacement_error_ms'] is not None and c['median_abs_displacement_error_ms']<=120 for c in checks)
    def group(k):
        items=[r for r in results if r['group']==k and r['variant']=='base']
        return {'count':len(items),'pass':sum(r['status']=='usable' for r in items),
                'expected_characters':sum(r['expected'] for r in items),'zero_spans':sum(r['zero_spans'] for r in items),
                'missing_or_extra_by_count':sum(r['count_difference'] for r in items),
                'rejections':dict(Counter(r['reason'] for r in items if 'reason' in r))}
    train,dev=group('train'),group('dev')
    result={'train':train,'dev':dev,'shift':{'trials':len(checks),'within_120ms':within,'expected_ms':400,'cases':checks},
            'shift_fixed_first_eight':[all_checks[f'train-{i:02}'] for i in range(1,9)],
            'shift_all_training':list(all_checks.values()),
            'automatic_gate':train['pass']>=16 and dev['pass']==9 and len(checks)==8 and within>=6,
            'human_reference':'not_measured','cases':results}
    store(out,result)
    print(json.dumps({k:v for k,v in result.items() if k not in {'cases','shift_all_training'}},ensure_ascii=False,allow_nan=False))


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','score'))
    p.add_argument('path',type=Path)
    p.add_argument('--raw',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.action=='prepare': prepare(a.path)
    else: score(a.path,json.loads(a.raw.read_text()),a.out)


if __name__=='__main__': main()
