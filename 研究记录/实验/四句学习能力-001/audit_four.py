"""Verify stored small-fit measurements and emit a public numeric receipt."""
import argparse
import json
import math
from pathlib import Path

from common import c, private_dir, read_json
from fit_four import INDICES, LR, MAX_EXTRA


def distance(a,b):
    r=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        next_row=[i]
        for j,y in enumerate(b,1):
            next_row.append(min(next_row[-1]+1,r[j]+1,r[j-1]+int(x!=y)))
        r=next_row
    return r[-1]


def main(work):
    work=private_dir(work)
    result=read_json(work/'result.json'); done=read_json(work/'exit.json')
    assert done['status']=='completed' and (work/'fit.exit').read_text().strip()=='0'
    assert (work/'smoke.exit').read_text().strip()=='0'
    assert read_json(work/'smoke/exit.json')['status']=='smoke_completed'
    records=[json.loads(x) for x in (work/'metrics.jsonl').read_bytes().splitlines()]
    assert [x['extra'] for x in records]==list(range(1,done['extra']+1))
    assert all(x['lr']==LR and math.isfinite(x['loss']) and math.isfinite(x['grad']) and x['pairs']>0 for x in records)
    nodes=result['nodes']; assert [n['extra'] for n in nodes]==list(range(0,done['extra']+1,2000))
    count=0
    for node in nodes:
        step=node['step']; ck=work/f'text-{step:05}.pt'
        assert step==1200+node['extra'] and c.file_sha256(ck)==node['checkpoint']
        assert read_json(ck.with_suffix('.json'))=={'step':step,'sha256':node['checkpoint']}
        scores=node['text']; raw=read_json(work/f'score-{step:05}/transcripts-private.json')
        assert scores==read_json(work/f'score-{step:05}/scores.json')
        assert [x['index'] for x in scores['cases']]==INDICES
        assert [x['index'] for x in node['fit']['cases']]==INDICES
        assert sum(x['chars'] for x in scores['cases'])==58
        for x,y in zip(scores['cases'],raw,strict=True):
            assert x['index']==y['index'] and len(y['ref'])==x['chars']
            assert x['edit_distance']==distance(y['ref'],y['heard'])==sum(x[k] for k in ('insertions','deletions','substitutions'))
            assert c.file_sha256(work/f"score-{step:05}/{x['index']}.wav")==x['sha256']
            count+=1
        assert scores['edits']==sum(x['edit_distance'] for x in scores['cases'])
        assert node['gate']==(node['fit']['r2']>.8 and node['fit']['delta_ratio']>.7 and scores['edits']<10 and not scores['hit_limit'])
    assert done['gate']==nodes[-1]['gate']
    assert done['gate'] or done['extra']==MAX_EXTRA
    head=read_json(work/'head-diagnostic.json') if not done['gate'] else None
    answer={'run':work.name,'exit':done,'protocol':read_json(work/'protocol.json'),
            'nodes':nodes,'verified_audio_tracks':count,'verified_updates':len(records),'head_diagnostic':head}
    print(json.dumps(answer,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('work',type=Path)
    main(p.parse_args().work)
