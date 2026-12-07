#!/usr/bin/env python3
"""Freeze existing held-out sources and deterministic diagnostic sample."""
import hashlib
import json
from pathlib import Path
import random

ROOT=Path('/data/wsl/语音信息合成')
HERE=Path(__file__).resolve().parent
OLD=ROOT/'实验/第三步重划-001/split'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path,data):
    with path.open('x') as stream:
        for row in data:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')


def main():
    split=HERE/'split'
    split.mkdir(exist_ok=False)
    manifests={label:read(OLD/f'full-{label}.jsonl') for label in ('train','valid','test','valid-select')}
    for field in ('source','audio','pcm_sha256'):
        seen=set()
        for label in ('train','valid','test'):
            values={row[field] for row in manifests[label]}
            if seen.intersection(values):
                raise ValueError('Split overlap '+field)
            seen.update(values)
    if len({r['pcm_sha256'] for r in manifests['train']}) != len(manifests['train']):
        raise ValueError('Duplicate training PCM')
    held_sources={r['source'] for label in ('valid','test') for r in manifests[label]}
    held_sources.update(('2026年07月12日14点场','2026年07月31日21点场'))
    dev=read(ROOT/'实验/整句续练对照-001/cases.jsonl')
    held_sources.update(row['source'] for row in dev)
    if held_sources.intersection({r['source'] for r in manifests['train']}):
        raise ValueError('Training intersects protected sources')
    for label,data in manifests.items():
        write(split/(label+'.jsonl'),data)
    rng=random.Random(29)
    diagnostic=[]
    for lo,hi in ((0,3),(3,5),(5,8),(8,13)):
        available=[r for r in manifests['valid-select'] if lo<=r['duration_s']<hi]
        rng.shuffle(available)
        diagnostic.extend(available[:8])
    if len(diagnostic)!=32:
        raise ValueError('Incomplete diagnostic bins')
    write(split/'diagnostic.jsonl',diagnostic)
    write(split/'smoke-train.jsonl',manifests['train'][:2])
    write(split/'smoke-valid.jsonl',manifests['valid-select'][:2])
    summary={label:{'clips':len(data),'hours':sum(r['duration_s'] for r in data)/3600,
                     'sources':len({r['source'] for r in data}),'original_sha256':sha(OLD/f'full-{label}.jsonl'),
                     'sha256':sha(split/(label+'.jsonl'))} for label,data in manifests.items()}
    (split/'audit.json').write_text(json.dumps({'manifests':summary,'protected_sources':sorted(held_sources),
                           'diagnostic_sha256':sha(split/'diagnostic.jsonl'),'all_split_intersections':0},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
