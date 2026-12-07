#!/usr/bin/env python3
"""Run real CPU ASR/speaker comparison over three already-rendered diagnostic arms."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

ROOT=Path('/data/wsl/语音信息合成')
HERE=Path(__file__).resolve().parent
PRIOR=ROOT/'实验/整句续练对照-001'
sys.path.insert(0,str(PRIOR))
import compare as c  # noqa: E402
from asr import VerifiedASR  # noqa: E402


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def key(row):
    return hashlib.sha256(str(Path(row['audio']).resolve()).encode()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment-root',type=Path,default=HERE)
    parser.add_argument('--labels',nargs=3,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    root=args.experiment_root
    repo=ROOT/'程序/UCAS-Speech-Dataset'
    speaker, templates=c.load_speaker(repo,ROOT/'模型/campplus',repo/'说话声纹.json')
    asr=VerifiedASR(repo=repo,model_dir=ROOT/'模型/ASR-project-verified-001',device='cpu',dtype='float32',batch_size=2,max_new_tokens=256,language='Chinese')
    asr.load()
    results=[]
    started=time.monotonic()
    for row in rows(root/'split/diagnostic.jsonl'):
        ident=key(row)
        tracks={'original':root/'score'/args.labels[0]/(ident+'-original.wav'),
                'reference':root/'score'/args.labels[0]/(ident+'-reference.wav')}
        for role,label in zip(('baseline','final','fusion'),args.labels):
            tracks[role]=root/'score'/label/(ident+'-prediction.wav')
        for role,path in tracks.items():
            info=sf.info(path)
            wave,rate=sf.read(path,dtype='float32')
            if rate!=24000 or info.channels!=1 or info.subtype!='PCM_16' or not np.isfinite(wave).all():
                raise ValueError('Invalid diagnostic audio '+str(path))
        with tempfile.TemporaryDirectory(prefix='quality-',dir=root) as temporary:
            temp=Path(temporary)
            wavs=[]
            for role,path in tracks.items():
                wave=c.read_mono(path,16000)
                target=temp/(role+'.wav')
                sf.write(target,wave,16000,subtype='PCM_16')
                wavs.append(target)
            transcripts=asr.transcribe(wavs)
            emb=speaker.embed(wavs)
            embeddings=np.asarray(emb)
            if len(transcripts)!=5 or len(embeddings)!=5 or not np.isfinite(embeddings).all():
                raise ValueError('Invalid quality output shape')
            reference=transcripts[0]['text']
            if not reference:
                raise ValueError('Empty original ASR transcript')
            item={'key':ident,'source':row['source'],'tracks':{}}
            for i,role in enumerate(tracks):
                transcript=transcripts[i]
                if transcript.get('error'):
                    raise ValueError(transcript['error'])
                text=transcript.get('text') or ''
                counts=c.edit_counts(c.normalize_text(reference),c.normalize_text(text))
                score=float(np.clip(templates@embeddings[i].reshape(-1),-1,1).max())
                item['tracks'][role]={'speaker_cosine':score,'edit_counts':counts,
                                      'characters':len(c.normalize_text(reference)),
                                      'avg_logprob':transcript.get('avg_logprob'),
                                      'audio_sha256':hashlib.sha256(tracks[role].read_bytes()).hexdigest()}
        results.append(item)
        print(json.dumps({'scored':len(results),'elapsed_s':time.monotonic()-started}),flush=True)
    aggregate={}
    for role in ('original','reference','baseline','final','fusion'):
        tracks=[r['tracks'][role] for r in results]
        edits=sum(sum(t['edit_counts'].get(k,0) for k in ('substitutions','deletions','insertions')) for t in tracks)
        chars=sum(t['characters'] for t in tracks)
        aggregate[role]={'speaker_cosine_median':float(np.median([t['speaker_cosine'] for t in tracks])),
                         'edit_count':edits,'characters':chars,'edit_rate':edits/chars if chars else None}
    output={'provenance':{'labels':args.labels,'asr':asr.verification,'reference':'same original audio machine transcript'},
            'aggregate':aggregate,'cases':results,'elapsed_s':time.monotonic()-started}
    args.out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(aggregate,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
