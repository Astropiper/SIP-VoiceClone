"""Audit text scores and matched step traces without regenerating audio."""
import argparse
import json
import math
from pathlib import Path

from common import c, private_dir, read_json
from audit_four import distance
from compare_history import STEPS


def score(folder):
    s=read_json(folder/'scores.json'); raw=read_json(folder/'transcripts-private.json')
    assert len(s['cases'])==len(raw)==19
    for x,y in zip(s['cases'],raw,strict=True):
        assert x['id']==y['id'] and x['chars']==len(y['ref'])
        assert x['edit_distance']==distance(y['ref'],y['heard'])==sum(x[k] for k in ('insertions','deletions','substitutions'))
        assert c.file_sha256(folder/f"{x['id']}.wav")==x['sha256']
    assert sum(x['edit_distance'] for x in s['cases'] if x['kind']=='dev')==s['dev']['edits']
    return s


def main(work):
    work=private_dir(work)
    traces={}; records={}
    for arm in ('control','history'):
        run=work/arm; end=read_json(run/'exit.json')
        assert end['status']=='completed' and end['step']==STEPS
        assert (work/(arm+'.exit')).read_text().strip()=='0'
        step_rows=[json.loads(x) for x in (run/'metrics.jsonl').read_bytes().splitlines()]
        assert [x['step'] for x in step_rows]==list(range(1,STEPS+1))
        assert all(math.isfinite(x['loss']) and math.isfinite(x['grad']) and len(set(x['indices']))==6 for x in step_rows)
        traces[arm]=[(x['indices'],x['lr']) for x in step_rows]
        assert {i for x,_ in traces[arm] for i in x}==set(range(1536))
        record=score(run/f'score-{STEPS:05}')
        ck=run/f'text-{STEPS:05}.pt'
        assert c.file_sha256(ck)==record['checkpoint'] and read_json(ck.with_suffix('.json'))=={'step':STEPS,'sha256':record['checkpoint']}
        p=read_json(run/'protocol.json')
        records[arm]={'exit':end,'protocol':p,'teacher_fit':read_json(run/'teacher-fit.json'),'score':record}
    assert traces['control']==traces['history']
    assert all(records['control']['protocol'][k]==records['history']['protocol'][k] for k in ('seed','steps','cache_sha256','start','allocation_sha256'))
    a=records['control']['score']; b=records['history']['score']
    regress=sum(b['scenes'][s]['edits']>a['scenes'][s]['edits'] for s in a['scenes'])
    same_unknown=all(x['unknown']==y['unknown'] for x,y in zip(a['cases'],b['cases'],strict=True))
    gain=a['dev']['edits']-b['dev']['edits']
    passed=gain>=15 and regress<=1 and same_unknown and not b['all_hits']
    seen=score(work/'seen-to-unseen/score-11200')
    assert (work/'seen.exit').read_text().strip()=='0'
    print(json.dumps({'run':work.name,'records':records,'trace_matched':True,'gain':gain,'regressed_scenes':regress,
           'same_unknown':same_unknown,'screen_pass':passed,'seen_to_unseen':seen,'verified_scores':57},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path)
    main(p.parse_args().work)
