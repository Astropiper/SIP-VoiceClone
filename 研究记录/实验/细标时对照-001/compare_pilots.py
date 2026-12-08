"""Cross-check frozen pilot files and compare only shared character boundaries."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


def quantiles(values):
    if not values:
        return None
    values=sorted(values)
    return {'n':len(values),'median_ms':round(statistics.median(values),3),
            'p90_ms':round(values[math.ceil(.9*len(values))-1],3),'max_ms':round(values[-1],3)}


def compare(root):
    def read(name): return json.loads((root/name).read_text())
    def digest(p):
        with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
    rows=read('fixed/cases.json'); scopes={r['id']:r for r in rows}
    assert len(scopes)==57 and all(digest(Path(r['wave']))==r['sha256'] for r in rows)
    raws={k:read(k+'-raw.json') for k in ('mfa','charsiu')}
    reports={k:read(k+'-result.json') for k in raws}
    scores={k:{r['id']:r for r in j['cases']} for k,j in reports.items()}
    counts={}; deviations={'start':[],'end':[]}; extremes={}
    for k,d in scores.items():
        assert set(d)==set(raws[k])==set(scopes)
        assert (root/(k+'-run.exit')).read_text().strip()=='0'
        for group,total in [('train',24),('dev',9)]:
            items=[r for r in d.values() if r['group']==group and r['variant']=='base']
            good=[r for r in items if r['status']=='usable']
            assert len(items)==total and len(good)==reports[k][group]['pass']
            records={r['id']:raws[k][r['id']] for r in items}
            counts.setdefault(k,{})[group]={'usable':len(good),'total':total,
                'zero_raw':sum(r['zero_spans'] for r in items),
                'unmatched_by_identity':sum(not r['identity_match'] for r in items),
                'unknown_characters':sum(len(r.get('oov_positions',[])) for r in records.values()),
                'frame_failures':sum(r.get('reason')=='no_frame_for_character' for r in items),
                'all_reasons':dict(Counter(r['reason'] for r in items if 'reason' in r))}
    overlap=[]
    for key,r in scopes.items():
        if r['variant']!='base' or any(d[key]['status']!='usable' for d in scores.values()): continue
        overlap.append(key)
        a,b=(d[key]['spans'] for d in raws.values())
        for i,((l1,h1,t1),(l2,h2,t2)) in enumerate(zip(a,b,strict=True)):
            assert t1==t2==r['text'][i] and l1<h1 and l2<h2
            for what,m,n in [('start',l1,l2),('end',h1,h2)]:
                error=abs(m-n)*1000
                deviations[what].append(error)
                if what not in extremes or error>extremes[what]['gap_ms']:
                    extremes[what]={'id':key,'character_position_1based':i+1,
                                    'gap_ms':error,'mfa_s':m,'charsiu_s':n}
    first8=[f'train-{i:02}' for i in range(1,9)]
    def hit(j): return j['median_abs_displacement_error_ms'] is not None and j['median_abs_displacement_error_ms']<=120
    shifts={k:{x['id']:x for x in j['shift_all_training']} for k,j in reports.items()}
    common=[i for i in overlap if i.startswith('train')][:8]
    return {'counts':counts,'paired_clips':dict(Counter(scopes[i]['group'] for i in overlap)),
         'paired_unsigned_gap_not_accuracy':{k:quantiles(v) for k,v in deviations.items()},'extremes':extremes,
         'shift':{k:{'historical_policy':j['shift']['within_120ms'],'n':j['shift']['trials'],
                     'same_first_8':sum(hit(shifts[k][i]) for i in first8),
                     'same_first_8_measured':sum(shifts[k][i]['median_abs_displacement_error_ms'] is not None for i in first8),
                     'first_8_usable_for_both':sum(hit(shifts[k][i]) for i in common),
                     'all_measured':sum(x['median_abs_displacement_error_ms'] is not None for x in shifts[k].values()),
                     'all_within':sum(hit(x) for x in shifts[k].values()),
                     'automatic_gate':j['automatic_gate']} for k,j in reports.items()},
         'common_shift_ids':common,'human_reference_used':False,'fixed_cases_sha256':digest(root/'fixed/cases.json')}


if __name__=='__main__':
    root=Path(sys.argv[1]); result=compare(root)
    with (root/'comparison.json').open('x') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
