"""Independently verify ladder receipts and export counts, never speech or transcripts."""
import argparse
import json
import math
from pathlib import Path

from common import c, private_dir, read_json
from ladder import NODES, rate


def distance(a,b):
    column=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):
            new.append(min(new[-1]+1,column[j]+1,column[j-1]+int(x!=y)))
        column=new
    return column[-1]


def main(work):
    work=private_dir(work)
    prepared=read_json(work/'prepared.json')
    assert c.file_sha256(work/'targets.pt')==prepared['cache_sha256']
    assert c.file_sha256(work/'training-private.jsonl')==prepared['training_sha256']
    assert c.file_sha256(work/'eval-private.json')==prepared['eval_sha256']
    protocol=read_json(work/'protocol.json'); assert protocol['nodes']==list(NODES) and not protocol['smoke']
    done=read_json(work/'exit.json'); assert done['status']=='completed' and done['scored']==list(NODES)
    assert done['updates']==NODES[-1] and done['unique_clips']==prepared['clips']
    assert all((work/f).read_text().strip()=='0' for f in ('prepare.exit','training.exit','smoke.exit'))
    cases=read_json(work/'eval-private.json')
    nodes=[]; total=0
    for step in NODES:
        path=work/f'text-{step:05}.pt'; sha=c.file_sha256(path)
        assert read_json(path.with_suffix('.json'))=={'step':step,'sha256':sha}
        node=read_json(work/f'node-{step:05}.json'); assert node['step']==step and node['checkpoint']==sha
        folder=work/f'score-{step:05}'
        scores=read_json(folder/'scores.json'); assert scores['step']==step and scores['checkpoint']==sha and scores['status']=='completed'
        private=read_json(folder/'transcripts-private.json')
        tracks=scores['cases']; assert len(tracks)==len(private)==len(cases)==19
        for raw,report,trans in zip(cases,tracks,private,strict=True):
            assert raw['id']==report['id']==trans['id'] and raw['kind']==report['kind'] and raw['scene']==report['scene']
            a=c.normalize_text(raw['text']); b=trans['heard']; assert a==trans['ref'] and len(a)==report['chars']
            assert report['edit_distance']==distance(a,b)==sum(report[k] for k in ('insertions','deletions','substitutions'))
            if 'swap' in raw:
                target,other=raw['swap']; assert report['swap_success']==(target in b and other not in b)
            assert c.file_sha256(folder/f"{raw['id']}.wav")==report['sha256']
            total+=1
        assert sum(r['edit_distance'] for r in tracks if r['kind']=='dev')==scores['dev']['edits']
        assert sum(r['edit_distance'] for r in tracks if r['kind']=='new')==scores['new']['edits']
        assert sum(r['hit_limit'] for r in tracks)==scores['all_hits']
        nodes.append({'measurement':scores,'timing':node})
    steps=[json.loads(line) for line in (work/'metrics.jsonl').read_bytes().splitlines()]
    assert [r['step'] for r in steps]==list(range(1,NODES[-1]+1))
    seen=set()
    for r in steps:
        assert len(r['indices'])==len(set(r['indices']))==6 and all(0<=i<prepared['clips'] for i in r['indices'])
        assert r['lr']==rate(r['step']) and r['pairs']>0 and math.isfinite(r['loss']) and math.isfinite(r['grad'])
        seen.update(r['indices'])
        if r['step'] in NODES:
            assert len(seen)==next(n['timing']['unique_clips'] for n in nodes if n['timing']['step']==r['step'])
    assert len(seen)==prepared['clips']
    print(json.dumps({'prepared':prepared,'protocol':protocol,'exit':done,'tracks_verified':total,
          'nodes':nodes,'allocation':read_json(work/'allocation.json')['statistics']},ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('work',type=Path)
    main(p.parse_args().work)
