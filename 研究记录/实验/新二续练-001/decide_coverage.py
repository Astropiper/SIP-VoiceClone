"""Select only on the fixed development bank after the matched second-round arms."""
import argparse
import json
from pathlib import Path
from decide import read_score, long_no_new


STEPS=(2000,4000,6000)


def load_run(directory):
    score=read_score(directory/'summary.json')
    rows=json.loads((directory/'scores-private.json').read_text())
    if score['split']!='development' or len(rows)!=56:
        raise ValueError('Incorrect development score')
    return score,{row['id']:row for row in rows}


def stats(score, legacy):
    a=score['aggregates']; b=legacy['aggregates']
    return {'nine':b['dev']['edits'],'legacy_new':b['new']['edits'],'legacy_pairs':sum(b['swap_pairs'].values()),
        'short_edits':a['short']['edits'],'short_chars':a['short']['chars'],'short_rejected':a['short']['rejected'],
        'new_pairs':sum(a['swap_pairs'].values()),'long_edits':a['long']['edits'],'long_chars':a['long']['chars'],
        'long_rendered':a['long']['n']-a['long']['rejected'],'control':b['control']['edits']}


def compare(base, control, expanded, b_legacy,c_legacy,e_legacy):
    b,br=base; c,cr=control; e,er=expanded
    for key in ('evaluator_sha256','question_sha256'):
        if not b[key]==c[key]==e[key]:
            raise ValueError(f'Mismatched {key}')
    if not set(br)==set(cr)==set(er) or any(br[k]['text']!=cr[k]['text'] or br[k]['text']!=er[k]['text'] for k in br):
        raise ValueError('Case IDs/text differ')
    bs,cs,es=stats(b,b_legacy),stats(c,c_legacy),stats(e,e_legacy)
    for key in ('short_chars','long_chars','control'):
        if not bs[key]==cs[key]==es[key]:
            raise ValueError(f'Fixed comparison {key} changed')
    common=[k for k,row in br.items() if row['kind']=='short' and all('unsupported' not in source[k] for source in (br,cr,er))]
    def common_edits(rows):
        return sum(rows[k]['score']['edit_distance'] for k in common)
    common_score={'chars':sum(br[k]['chars'] for k in common),'parent':common_edits(br),'control':common_edits(cr),'expanded':common_edits(er),'cases':len(common)}
    bl=b['aggregates']['long_flags']; el=e['aggregates']['long_flags']
    newly_rendered=[k for k in el if bl[k]['rejected'] and not el[k]['rejected']]
    checks={
        'short_relative_15_percent_vs_control': cs['short_edits']>0 and 100*es['short_edits']<=85*cs['short_edits'],
        'common_support_no_regression': bool(common) and common_score['expanded']<=min(common_score['parent'],common_score['control']),
        'legacy_nine_no_regression': es['nine']<=bs['nine'],
        'legacy_pairs_no_regression': es['legacy_pairs']>=max(bs['legacy_pairs'],cs['legacy_pairs']),
        'new_pairs_no_regression': es['new_pairs']>=max(bs['new_pairs'],cs['new_pairs']),
        'long_rendered_increase': es['long_rendered']>bs['long_rendered'],
        'long_no_new_flags': long_no_new(bl,el) and all(not el[k]['missing'] and not el[k]['repeat'] and not el[k]['tail'] for k in newly_rendered),
        'no_new_short_swap_rejections': all(e['aggregates'][kind]['rejected']<=b['aggregates'][kind]['rejected'] and e['aggregates'][kind]['frame_limit']<=b['aggregates'][kind]['frame_limit'] for kind in ('short','swap')),
    }
    return {'step':e['step'],'expanded_sha256':e['checkpoint_sha256'],'control_sha256':c['checkpoint_sha256'],
        'parent':bs,'control':cs,'expanded':es,'common_short':common_score,'checks':checks,'all_machine_checks_pass':all(checks.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--parent-legacy',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--expanded',type=Path,required=True)
    p.add_argument('--data-receipt',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    cp,ep=[json.loads((folder/'protocol.json').read_text()) for folder in (args.control,args.expanded)]
    data=json.loads(args.data_receipt.read_text())
    if data['status']!='success' or (cp['data_sha256'],ep['data_sha256'])!=(data['control_sha256'],data['expanded_sha256']) or cp['config']['vocab_size']!=data['vocab_size']:
        raise ValueError('Coverage caches are not the frozen pair')
    for key in ('initial_sha256','config','seed','steps','batch','threads','parent_sha256','script_sha256'):
        if cp[key]!=ep[key]: raise ValueError(f'Training mismatch: {key}')
    if cp['rows']!=507 or not 1000<=ep['rows']<=1500:
        raise ValueError('Data arms wrong sizes')
    for folder in (args.control,args.expanded):
        ex=json.loads((folder/'exit.json').read_text())
        if ex['status']!='completed' or ex['step']!=6000 or ex['saved']!=list(STEPS):
            raise ValueError('Incomplete arm')
    base=load_run(args.parent); legacy=read_score(args.parent_legacy/'summary.json')
    if cp['parent_sha256']!=base[0]['checkpoint_sha256']:
        raise ValueError('Parent not the frozen retained checkpoint')
    rows=[]
    for step in STEPS:
        name=f'{step:05d}'
        c,e=[load_run(folder/f'score-{name}') for folder in (args.control,args.expanded)]
        if c[0]['step']!=step or e[0]['step']!=step: raise ValueError('Wrong score step')
        for score, folder, protocol in ((c[0],args.control,cp),(e[0],args.expanded,ep)):
            ref=json.loads((folder/f'text-{name}.json').read_text())
            if (score['step'],score['checkpoint_sha256'],score['cache_sha256'])!=(ref['step'],ref['sha256'],protocol['data_sha256']):
                raise ValueError(f'Wrong score identity: {folder} {name}')
        cl,el=[read_score(folder/f'legacy-{name}'/'summary.json') for folder in (args.control,args.expanded)]
        for legacy_score, score, folder in ((cl,c[0],args.control),(el,e[0],args.expanded)):
            identity=json.loads((folder/f'legacy-{name}'/'identity.json').read_text())
            if legacy_score['step']!=step or any(identity[k]!=score[k] for k in ('step','checkpoint_sha256','cache_sha256')):
                raise ValueError(f'Legacy score identity mismatch: {folder} {name}')
        rows.append(compare(base,c,e,legacy,cl,el))
    passing=[x for x in rows if x['all_machine_checks_pass']]
    chosen=min(passing,key=lambda x:(x['expanded']['short_edits'],x['expanded']['nine'],x['step'])) if len(passing)>=2 else None
    result={'scope':'development machine checks only; human acceptance pending','passing':len(passing),'rows':rows,
        'selected_arm':'expanded' if chosen else 'parent', 'retained_step':chosen['step'] if chosen else base[0]['step'],
        'retained_sha256':chosen['expanded_sha256'] if chosen else base[0]['checkpoint_sha256']}
    with args.out.open('x') as f: json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
