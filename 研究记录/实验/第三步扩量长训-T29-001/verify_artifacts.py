#!/usr/bin/env python3
"""Verify completed experiment artifacts without loading model weights."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import soundfile as sf
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment-root',type=Path,required=True)
    parser.add_argument('--labels',nargs='+',required=True)
    args=parser.parse_args()
    root=args.experiment_root
    score_dir=root/'score' if (root/'score').is_dir() else root/'scores'
    runs_dir=root/'runs' if (root/'runs').is_dir() else root/'training'
    report={'scores':{},'checkpoints':{},'launches':{}}
    for label in args.labels:
        path=score_dir/label
        summary_path=path/'summary.json'
        metrics_path=path/'metrics.json'
        missing=[str(item) for item in (summary_path,metrics_path) if not item.exists()]
        if missing:
            raise ValueError('Missing score evidence (remote originals required): '+', '.join(missing))
        summary=json.loads(summary_path.read_text())
        records=json.loads(metrics_path.read_text())
        if not records or len(records)!=summary['clips']:
            raise ValueError('Scored clip count differs '+str(path))
        checkpoint=Path(summary['checkpoint'])
        if not checkpoint.is_absolute():
            checkpoint=root/checkpoint
        if sha(checkpoint)!=summary['checkpoint_sha256']:
            raise ValueError('Scored checkpoint mutated '+str(checkpoint))
        frames=sum(r['mel_frames'] for r in records)
        if frames<=0:
            raise ValueError('Scored metrics have no frames '+str(path))
        recomputed=sum(r['mel_l1']*r['mel_frames'] for r in records)/frames
        if not math.isfinite(recomputed) or abs(recomputed-summary['frame_weighted_mel_l1'])>1e-12:
            raise ValueError('Aggregate does not match per-clip values '+str(path))
        audio=[]
        for file in sorted(path.glob('*.wav')):
            wave, rate=sf.read(file,dtype='float32')
            info=sf.info(file)
            if rate!=24000 or wave.ndim!=1 or not len(wave) or not np.isfinite(wave).all() or info.subtype!='PCM_16':
                raise ValueError('Audio contract mismatch '+str(file))
            audio.append({'file':file.name,'sha256':sha(file),'samples':len(wave)})
        report['scores'][label]={'clips':len(records),'frame_weighted_mel_l1':recomputed,'audio':audio}
    if not runs_dir.is_dir():
        raise ValueError('Missing runs/training directory (remote originals required): '+str(runs_dir))
    for folder in sorted(runs_dir.iterdir()):
        if not folder.is_dir() or folder.name.startswith('smoke'):
            continue
        exit_path=folder/'exit.json'
        if not exit_path.exists():
            raise ValueError('Run exit evidence missing '+str(folder))
        status=json.loads(exit_path.read_text())
        if status['status'] not in ('completed','deadline_stopped','stage_completed'):
            raise ValueError('Run did not finish cleanly '+str(folder))
        report['checkpoints'][folder.name]={'exit':status,'sha256':{p.name:sha(p) for p in folder.glob('*.pt')}}
    launches=root/'launches'
    if not launches.is_dir():
        raise ValueError('Missing launches directory (remote originals required): '+str(launches))
    for path in sorted(launches.glob('*.json')):
        launch=json.loads(path.read_text())
        if 'exit_code' not in launch:
            raise ValueError('Launch exit missing '+str(path))
        report['launches'][path.stem]={'exit_code':launch['exit_code'],'started':launch['started'],'finished':launch['finished']}
    destination=root/'verified-artifacts.json'
    destination.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'verified_score_sets':len(report['scores']),'verified_runs':len(report['checkpoints']),
                      'verified_launches':len(report['launches'])}),flush=True)


if __name__=='__main__':
    main()
