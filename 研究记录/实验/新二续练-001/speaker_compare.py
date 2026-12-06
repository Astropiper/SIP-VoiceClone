"""Three-way developer-only comparisons with the pinned offline speaker model."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT=Path('/data/wsl/语音信息合成')
RUN=ROOT/'实验/新二续练-T23-001'
PAIR=ROOT/'实验/整句续练对照-001'
REPO=ROOT/'程序/UCAS-Speech-Dataset'
MODEL=ROOT/'模型/campplus'
TEMPLATE=REPO/'说话声纹.json'
PINS={
    PAIR/'cases.jsonl':'02f0fa2a31a03ba6f6314282a45508f4053234ecbf4835b9cdf78a2e57a46cc6',
    MODEL/'campplus_cn_common.bin':'3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8',
    MODEL/'configuration.json':'6f7acaf1e81ca121f4a3c71b6ddb66beec24350a3ef330e2c846f17829176a8f',
    TEMPLATE:'09cdc610abbe0f93ac1b7161d88e0675310a1ecf41959c56303ca1f4e85f80c7'}


def stats(vals):
    valid=[x for x in vals if x is not None]
    return {'n':len(valid),'missing':len(vals)-len(valid),'median':statistics.median(valid) if valid else None,
        'min':min(valid) if valid else None}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--long-scores',type=Path,help='optional generated DEVELOPMENT long cases for three-window checks')
    args=p.parse_args(); os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',
        OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    sys.path.insert(0,str(PAIR))
    import torch
    import compare as c
    import numpy as np
    import soundfile as sf
    assert torch.version.cuda is None
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    legacy=args.legacy.resolve(); out=args.out.resolve()
    assert legacy.is_relative_to(RUN) and out.is_relative_to(RUN) and not out.is_relative_to(legacy)
    assert all(c.file_sha256(path)==sha for path,sha in PINS.items())
    cases=[json.loads(line) for line in (PAIR/'cases.jsonl').read_text().splitlines() if line.strip()]
    replay=json.loads((legacy/'summary.json').read_text()); assert len(cases)==9 and replay['status']=='completed'
    rows={row['id']:row for row in replay['rows']}
    out.mkdir(mode=0o700,exist_ok=False)
    started=time.monotonic()
    model,templates=c.load_speaker(REPO,MODEL,TEMPLATE)
    from voicedata.sv import score_embeddings
    assert np.asarray(templates).shape==(26,192)
    def checked(path, parent, digest):
        assert path.resolve().parent==parent.resolve() and c.file_sha256(path)==digest
        return c.read_mono(path,16000)
    def score(wav, tmp, label):
        if len(wav)<9600 or not np.isfinite(wav).all() or np.max(np.abs(wav))<1e-8:
            return None
        path=Path(tmp)/f'{label}.wav'; sf.write(path,c.loudness_match(wav),16000,subtype='PCM_16')
        emb=model.embed([path]); assert emb.shape==(1,192) and np.isfinite(emb).all()
        value,_=score_embeddings(emb,templates)
        return float(np.clip(value[0],-1,1))
    result=[]
    for i,row in enumerate(cases,1):
        key=f'{i:04d}'; a,b=rows[key],rows[key+'-real']; assert a['kind']=='dev' and b['kind']=='control'
        files={'original':(Path(row['audio']),PAIR/'case-audio',row['sha256']),
            'real_features':(legacy/'audio'/f'{key}-real.wav',legacy/'audio',b['audio']['sha256']),
            'prediction':(legacy/'audio'/f'{key}-prediction.wav',legacy/'audio',a['audio']['sha256'])}
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            tracks={role:score(checked(*triple),tmp,role) for role,triple in files.items()}
        result.append({'id':key,'tracks':tracks})
    roles=('original','real_features','prediction')
    report={'step':replay['step'],'legacy_summary_sha256':c.file_sha256(legacy/'summary.json'),
        'tracks':{key:stats([row['tracks'][key] for row in result]) for key in roles},'rows':result,
        'pins':{path.name:sha for path,sha in PINS.items()},'scope':'fixed template max cosine, not human similarity'}
    for name,x,y in [('real_minus_original','real_features','original'),('prediction_minus_real','prediction','real_features')]:
        report[name]=stats([row['tracks'][x]-row['tracks'][y] if row['tracks'][x] is not None and row['tracks'][y] is not None else None for row in result])
    if args.long_scores:
        folder=args.long_scores.resolve(); assert folder.is_relative_to(RUN)
        meta=json.loads((folder/'summary.json').read_text()); assert meta['split']=='development' and meta['status']=='completed'
        long_rows=[]
        for row in json.loads((folder/'scores-private.json').read_text()):
            if row['kind']!='long': continue
            if 'audio' not in row:
                long_rows.append({'id':row['id'],'rejected':row['rejected']}); continue
            wave=checked(folder/'audio'/row['audio'],folder/'audio',row['sound']['sha256'])
            window=len(wave)//3
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                values=[score(wave[start:end],tmp,f'part-{i}') for i,(start,end) in enumerate(((0,window),(window,2*window),(2*window,len(wave))))]
            long_rows.append({'id':row['id'],'first_middle_last':values,'seconds':len(wave)/16000})
        report['long_rows']=long_rows
    report['seconds']=time.monotonic()-started
    with (out/'speaker.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(report['tracks'],ensure_ascii=False),flush=True)


if __name__=='__main__': main()
