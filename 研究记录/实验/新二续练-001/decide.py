"""Predeclared first-round decision. Uses only development score summaries."""
import argparse
import json
from pathlib import Path


def read_score(path):
    d = json.loads(path.read_text())
    if d.get('status') != 'completed':
        raise ValueError(f'Incomplete score: {path}')
    return d


def long_no_new(base, candidate):
    if set(base) != set(candidate):
        raise ValueError('Long case IDs differ')
    for key, row in candidate.items():
        control = base[key]
        if not set(row['missing']) <= set(control['missing']) or not set(row['repeat']) <= set(control['repeat']):
            return False
        if row['tail'] and not control['tail']:
            return False
        if row['rejected'] and row['rejected'] != control['rejected']:
            return False
    return True


def directly_compare(base, candidate, old_base, old_candidate):
    if candidate['split'] != 'development' or base['split'] != 'development':
        raise ValueError('Do not select on final questions')
    for key in ('question_sha256','evaluator_sha256'):
        if candidate[key] != base[key]:
            raise ValueError(f'Evaluator mismatch: {key}')
    a,b = base['aggregates'],candidate['aggregates']
    oa,ob = old_base['aggregates'],old_candidate['aggregates']
    for kind in ('short','swap','long'):
        if (a[kind]['n'],a[kind]['chars']) != (b[kind]['n'],b[kind]['chars']):
            raise ValueError('Question counts differ')
    for kind in ('dev','new','control'):
        if oa[kind]['chars'] != ob[kind]['chars']:
            raise ValueError('Legacy question counts differ')
    for old,new in ((oa['swap_pairs'],ob['swap_pairs']),(a['swap_pairs'],b['swap_pairs'])):
        if set(old) != set(new):
            raise ValueError('Swap IDs differ')
    checks = {
        'nine_at_least_8_fewer': ob['dev']['edits'] <= oa['dev']['edits']-8,
        'new_short_relative_15_percent': a['short']['edits']>0 and 100*b['short']['edits']<=85*a['short']['edits'],
        'legacy_swaps_no_regression': sum(ob['swap_pairs'].values())>=sum(oa['swap_pairs'].values()),
        'new_swaps_no_regression': sum(b['swap_pairs'].values())>=sum(a['swap_pairs'].values()),
        'no_new_long_machine_flags': long_no_new(a['long_flags'],b['long_flags']),
        'no_new_rejections_or_legacy_truncations': all(b[k]['rejected']<=a[k]['rejected'] and b[k]['frame_limit']<=a[k]['frame_limit'] for k in ('short','swap','long')) and all(ob[k]['hit_limit']<=oa[k]['hit_limit'] for k in ('dev','new')),
        'real_feature_control_unchanged': oa['control']['edits']==ob['control']['edits'],
    }
    return {'step':candidate['step'],'checkpoint_sha256': candidate['checkpoint_sha256'],
        'legacy_nine':ob['dev']['edits'],'legacy_new':ob['new']['edits'],'short':b['short']['edits'],
        'long':b['long']['edits'],'short_chars':b['short']['chars'],'long_chars':b['long']['chars'],
        'legacy_pairs':sum(ob['swap_pairs'].values()),'new_pairs':sum(b['swap_pairs'].values()),
        'checks':checks,'all_machine_checks_pass':all(checks.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--legacy-base',type=Path,required=True)
    p.add_argument('--candidates',nargs='+',type=Path,required=True)
    p.add_argument('--legacy-candidates',nargs='+',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    base,old=read_score(args.base),read_score(args.legacy_base)
    if base['step']!=6000 or old['step']!=6000:
        raise ValueError('Expected 6000 base')
    paired=[(read_score(x),read_score(y)) for x,y in zip(args.candidates,args.legacy_candidates,strict=True)]
    if len(paired)!=3 or {x['step'] for x,_ in paired}!={8000,10000,12000} or any(x['step']!=y['step'] for x,y in paired):
        raise ValueError('Expected one matched score pair per checkpoint step')
    rows=[directly_compare(base,candidate,old,legacy) for candidate,legacy in paired]
    passing=[x for x in rows if x['all_machine_checks_pass']]
    retained=min(passing,key=lambda x:(x['short'],x['legacy_nine'],x['step'])) if len(passing)>=2 else None
    decision={'scope':'development, machine checks only; human acceptance pending','passing':len(passing),'rows':rows,
        'retained_step':retained['step'] if retained else 6000,
        'retained_sha256':retained['checkpoint_sha256'] if retained else base['checkpoint_sha256']}
    with args.out.open('x') as f:
        json.dump(decision,f,ensure_ascii=False,indent=2)
    print(json.dumps(decision,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
