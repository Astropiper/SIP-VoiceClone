"""Collect only numeric and integrity evidence from completed private runs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def training(folder, first, last, steps):
    exit=load(folder/'exit.json'); protocol=load(folder/'protocol.json')
    if exit['status']!='completed' or exit['step']!=last:
        raise ValueError(f'Incomplete training {folder}')
    rows=[json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
    if [row['step'] for row in rows]!=list(range(first,last+1)):
        raise ValueError('Training sequence mismatch')
    for row in rows:
        if not all(math.isfinite(row[k]) for k in ('loss','acoustic','duration','gradient_norm','lr')):
            raise ValueError('Nonfinite training values')
    ckpts={}
    for step in steps:
        path=folder/f'text-{step:05d}.pt'; receipt=load(path.with_suffix('.json'))
        if receipt['step']!=step or receipt['sha256']!=sha(path):
            raise ValueError('Checkpoint receipt mismatch')
        ckpts[str(step)]={'sha256':receipt['sha256'],'bytes':path.stat().st_size}
    windows=[]
    for step in steps:
        window=[r for r in rows if step-200<r['step']<=step]
        windows.append({'step':step,'n':len(window),'median_loss':statistics.median(r['loss'] for r in window),
                        'median_acoustic':statistics.median(r['acoustic'] for r in window),
                        'median_duration':statistics.median(r['duration'] for r in window)})
    return {'exit':exit,'protocol':protocol,'completed_updates':len(rows),'checkpoints':ckpts,
        'metrics_sha256':sha(folder/'metrics.jsonl'),'last_200_step_windows':windows}


def score(path):
    d=load(path)
    if d['status']!='completed':raise ValueError('score incomplete')
    return {k:d[k] for k in ('step','status','aggregates','checkpoint_sha256','cache_sha256','split','question_sha256','evaluator_sha256','seconds') if k in d}|{'summary_sha256':sha(path)}


def audio_audit(directory):
    data=load(directory/'scores-private.json')
    records=[]
    for row in data:
        rec={'id':row['id'],'kind':row['kind'],'chars':row['chars'],'edits':row['score']['edit_distance']}
        if 'rejected' in row:
            rec['rejected']=row['rejected']
        else:
            path=directory/'audio'/row['audio']; metadata=row['sound']
            if sha(path)!=metadata['sha256']:raise ValueError('Audio hash mismatch')
            rec.update({'sha256':metadata['sha256'],'seconds':metadata['seconds'],'peak':metadata['peak'],'rail_samples':metadata['rail_samples']})
        records.append(rec)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();r=args.root
    first=r/'run-6000-12000-exact'; steps=(8000,10000,12000); cover=(2000,4000,6000)
    result={'preflight':load(r/'合作/preflight-exact/preflight.json'),'stopped_attempt':load(r/'合作/run-6001-12000/exit.json'),
        'question_lock':load(r/'锁定题-v3/LOCK-RECEIPT.json'),
        'first_training':training(first,6001,12000,steps),
        'first_decision':load(r/'first-decision.json'),
        'first_scores':{'6000':{'legacy':score(r/'baseline-legacy-replay/summary.json'),'new':score(r/'score-06000-v3/summary.json')}}}
    for step in steps:
        n=f'{step:05d}';result['first_scores'][str(step)]={'legacy':score(first/f'score-{n}'/'summary.json'),'new':score(r/f'score-{n}-v3'/'summary.json')}
    result['fixed_vocab_data']=load(r/'扩量数据-001/receipt.json')
    result['coverage_data']=load(r/'扩量覆盖数据-001/receipt.json')
    result['coverage_training']={arm:training(r/f'coverage-{arm}',1,6000,cover) for arm in ('control','expanded')}
    result['coverage_parent_score']=score(r/'coverage-parent-score/summary.json')
    result['coverage_decision']=load(r/'coverage-decision.json')
    result['coverage_scores']={arm:{str(step):{'legacy':score(r/f'coverage-{arm}/legacy-{step:05d}/summary.json'),
        'new':score(r/f'coverage-{arm}/score-{step:05d}/summary.json')} for step in cover} for arm in ('control','expanded')}
    result['final_score']=score(r/'final-retained/summary.json')
    result['final_audio']=audio_audit(r/'final-retained')
    result['release']=load(r/'FINAL-RELEASE.json')
    result['speaker']={key:load(r/key/'speaker.json') for key in ('speaker-baseline','speaker-expanded')}
    result['human_acceptance']='pending; no reviewers signed'
    with args.out.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('Verified training logs, checkpoints, final WAV hashes; wrote numeric evidence',args.out)


if __name__=='__main__':main()
