"""Score all full-length outputs with the unchanged offline ASR policy."""
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile

os.umask(0o077)
ROOT=Path('/data/wsl/语音信息合成')
sys.path.insert(0,str(ROOT/'实验/整句续练对照-001'))
import numpy as np
import compare as c
import soundfile as sf
import torch


def main(work):
    assert torch.version.cuda is None
    assert all(os.environ.get(key)=='1' for key in ('HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TRANSFORMERS_OFFLINE'))
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    ports={arm:json.loads((work/arm/'generation.json').read_bytes()) for arm in ('old','new')}
    expected=[f'{i:04}' for i in range(1,10)]+['new-1','new-2']+[f'probe-{i}' for i in range(1,5)]
    trace={}; checkpoints={}
    for arm,report in ports.items():
        end=json.loads((work/arm/'exit.json').read_bytes()); assert end['status']=='completed' and end['step']==1200
        assert (work/f'{arm}.exit').read_text().strip()=='0'
        assert report['checkpoint']=='text-1200.pt'
        checkpoints[arm]=c.file_sha256(work/arm/report['checkpoint'])
        assert report['sha256']==checkpoints[arm]
        receipt=json.loads((work/arm/'text-1200.json').read_bytes())
        assert receipt=={'step':1200,'sha256':checkpoints[arm]}
        metrics=[json.loads(x) for x in (work/arm/'metrics.jsonl').read_text().splitlines()]
        assert [x['step'] for x in metrics]==list(range(1,1201))
        trace[arm]=[x['indices'] for x in metrics]
        assert all(len(ids)==len(set(ids))==6 and min(ids)>=0 and max(ids)<160 for ids in trace[arm])
        assert [r['id'] for r in report['rows']]==expected
    assert trace['old']==trace['new']
    repo=c.find_repo(ROOT,None)
    asr=c.VerifiedASR(repo=repo,model_dir=ROOT/'模型/ASR-project-verified-001', device='cpu',dtype='float32',
                      batch_size=2,max_new_tokens=256,language='Chinese')
    asr.load()
    results=[]; private=[]; failures=[]
    for x,y in zip(ports['old']['rows'],ports['new']['rows'],strict=True):
        assert all(x[k]==y[k] for k in ('id','text','kind','scene'))
        tracks={'old':x['tracks']['prediction'],'new':y['tracks']['prediction']}
        if y['kind']=='dev': tracks['real_features']=y['tracks']['real_features']
        ref=c.normalize_text(y['text']); assert ref
        probe=int(y['id'].split('-')[1])-1 if y['kind']=='probe' else None
        if probe is not None:
            assert ref==('今天我们去北京','今天我们去上海','请把门打开','请把灯打开')[probe]
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            paths=[]
            for name,t in tracks.items():
                path=Path(t['path']).resolve(strict=True)
                owner='new' if name=='real_features' else name
                assert path.parent==work/owner/'audio' and c.file_sha256(path)==t['sha256']
                wav=c.read_mono(path,16000)
                assert wav.size>0 and np.isfinite(wav).all() and abs(wav.size/16000-t['seconds'])<.0002
                dst=Path(tmp)/(name+'.wav'); sf.write(dst,c.loudness_match(wav),16000,subtype='PCM_16'); paths.append(str(dst))
            try:
                logs=asr.transcribe(paths)
            except Exception as exc:
                logs=[{'text':None,'error':f'{type(exc).__name__}: {exc}'} for _ in paths]
        rs={}
        for (name,t),a in zip(tracks.items(),logs,strict=True):
            if a['error'] is not None or not isinstance(a['text'],str):
                failures.append({'id':y['id'],'track':name})
                local={'edit_distance':None}
                words=''
            else:
                words=c.normalize_text(a['text']); local=c.edit_counts(ref,words)
            if probe is not None:
                target=('北京','上海','门','灯'); local['probe_success']=target[probe] in words and target[probe^1] not in words
                local['target_present']=target[probe] in words
                local['other_variant_present']=target[probe^1] in words
            rs[name]=local|{k:t[k] for k in ('seconds','frames')}|{'unknown':t.get('unknown',0),'hit_limit':t.get('hit_limit',False)}
        results.append({'id':y['id'],'scene':y['scene'],'kind':y['kind'],'n':len(ref),'tracks':rs})
        private.append({'id':y['id'],'reference':y['text'],'recognitions':dict(zip(tracks,logs,strict=True))})
        print('scored',y['id'],flush=True)
    c.exclusive_write_json(work/'transcripts-private.json',private)
    if failures:
        c.exclusive_write_json(work/'scores.json',{'status':'asr_failed','failures':failures,'cases':results,
                                                 'candidate_gate':False,'checkpoints':checkpoints})
        print(json.dumps({'status':'asr_failed','failures':failures}),flush=True)
        return 2
    def group(name,kind):
        subset=[r for r in results if r['kind']==kind and name in r['tracks']]
        rr=[r['tracks'][name] for r in subset]
        return {'n':len(rr),'characters':sum(r['n'] for r in subset),'edits':sum(m['edit_distance'] for m in rr),
                'median_seconds':statistics.median(m['seconds'] for m in rr),'unknown':sum(m['unknown'] for m in rr),
                'hit_limit':sum(m['hit_limit'] for m in rr)}
    groups={kind:{name:group(name,kind) for name in (('old','new','real_features') if kind=='dev' else ('old','new'))} for kind in ('dev','new','probe')}
    assert groups['dev']['old']['characters']==148 and groups['dev']['new']['n']==9
    by_scene={}
    for r in (r for r in results if r['kind']=='dev'):
        x=by_scene.setdefault(r['scene'],{'n':0,'old':0,'new':0,'real_features':0}); x['n']+=r['n']
        for k,m in r['tracks'].items(): x[k]+=m['edit_distance']
    assert len(by_scene)==4
    probes={arm:[all(results[i]['tracks'][arm]['probe_success'] for i in indexes) for indexes in ((11,12),(13,14))] for arm in ('old','new')}
    unknowns_match=all(r['tracks']['new']['unknown']==r['tracks']['old']['unknown'] for r in results)
    conditions={'absolute_dev':groups['dev']['new']['edits']<=111,
        'matched_improvement':groups['dev']['old']['edits']-groups['dev']['new']['edits']>=15,
        'scene_check':sum(r['new']>r['old'] for r in by_scene.values())<=1,
        'unknown':unknowns_match,
        'cap':not any(g['new']['hit_limit'] for g in groups.values()),'both_swap_pairs':all(probes['new'])}
    summary={'status':'completed','groups':groups,'by_scene':by_scene,'swap_pairs':probes,'conditions':conditions,
             'candidate_gate':all(conditions.values()),'cases':results,'batch_trace_identical':True,
             'checkpoints':checkpoints,'batch_trace_sha256':c.sha256_bytes(json.dumps(trace['old']).encode()),
             'asr':{'pinned_model':asr.verification['pinned'],'device':'cpu','dtype':'float32','batch_size':2,
                    'max_new_tokens':256,'language':'Chinese','errors':0}}
    c.exclusive_write_json(work/'scores.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'},ensure_ascii=False),flush=True)
    return 0


if __name__=='__main__': raise SystemExit(main(Path(sys.argv[1]).resolve(strict=True)))
