"""Read-only independent distance and batch trace audit for history restriction."""
import argparse
import json
import math
from pathlib import Path
from common import c,private_dir,read_json


def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        out=[i]
        for j,y in enumerate(b,1):out.append(min(out[-1]+1,row[j]+1,row[j-1]+int(x!=y)))
        row=out
    return row[-1]


def main(work):
    work=private_dir(work);records={};traces={}
    diag=read_json(work/'diagnostic.json');raw=read_json(work/'diagnostic-private.json')
    assert len(diag['cases'])==len(raw)==9
    for a,b in zip(diag['cases'],raw,strict=True):
        assert a['id']==b['id']
        for k,heard in b['recognitions'].items(): assert a['scores'][k]['edit_distance']==distance(c.normalize_text(b['reference']),heard)
    assert (work/'diagnostic.exit').read_text().strip()=='0'
    for arm in ('control','restricted'):
        folder=work/arm;end=read_json(folder/'exit.json')
        assert end['status']=='completed' and end['step']==10000 and (work/(arm+'.exit')).read_text().strip()=='0'
        metrics=[json.loads(x) for x in (folder/'metrics.jsonl').read_bytes().splitlines()]
        assert [x['step'] for x in metrics]==list(range(1,10001))
        assert all(math.isfinite(x['loss']) and math.isfinite(x['grad']) and len(set(x['indices']))==6 for x in metrics)
        traces[arm]=[(x['indices'],x['lr']) for x in metrics]
        assert {j for ids,_ in traces[arm] for j in ids}==set(range(1536))
        score=read_json(folder/'score-10000/scores.json');raw=read_json(folder/'score-10000/transcripts-private.json')
        assert len(score['cases'])==len(raw)==19
        for a,b in zip(score['cases'],raw,strict=True):
            assert a['id']==b['id'] and a['chars']==len(b['ref'])
            assert a['edit_distance']==distance(b['ref'],b['heard'])
            assert c.file_sha256(folder/f"score-10000/{a['id']}.wav")==a['sha256']
        checkpoint=c.file_sha256(folder/'text-10000.pt')
        assert checkpoint==score['checkpoint'] and read_json(folder/'text-10000.json')=={'step':10000,'sha256':checkpoint}
        records[arm]={'exit':end,'protocol':read_json(folder/'protocol.json'),'score':score}
    assert traces['control']==traces['restricted']
    a=records['control']['score'];b=records['restricted']['score']
    gain=a['dev']['edits']-b['dev']['edits']
    regress=sum(b['scenes'][s]['edits']>a['scenes'][s]['edits'] for s in a['scenes'])
    unknown=all(x['unknown']==y['unknown'] for x,y in zip(a['cases'],b['cases'],strict=True))
    print(json.dumps({'diagnostic':diag,'records':records,'same_trace':True,'gain':gain,'regressed_scenes':regress,
        'pass':gain>=15 and regress<=1 and unknown and not b['all_hits'],'audited_tracks':54+38},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);main(p.parse_args().work)
