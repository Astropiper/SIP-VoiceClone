"""Score the prespecified exit checkpoint, keeping reference-derived diagnostics separate."""
import argparse
import collections
import statistics
from pathlib import Path

from common import (PILOT, asr_from_pilot, at_counts, c, context, frame_counts, predict,
                    previous, private_dir, read_json, recognize, torch, write_json)


def stat(rows, pred):
    return {'n': len(rows), 'characters': sum(r['n'] for r in rows),
            'edits': sum(r['tracks'][pred]['edit_distance'] for r in rows),
            'median_seconds': statistics.median(r['tracks'][pred]['seconds'] for r in rows),
            'unknown': sum(r['tracks'][pred]['unknown'] for r in rows),
            'hit': sum(r['tracks'][pred]['hit_limit'] for r in rows)}


def check_gate(rows, control, candidate):
    a, b = stat(rows, control), stat(rows, candidate)
    scenes = {s: {k: sum(r['tracks'][k]['edit_distance'] for r in rows if r['scene'] == s)
                  for k in (control, candidate)} for s in sorted({r['scene'] for r in rows})}
    return {control: a, candidate: b, 'scenes': scenes, 'gain': a['edits'] - b['edits'],
            'regressed_scenes': sum(row[candidate] > row[control] for row in scenes.values())}


def swaps_for(rows, key, label):
    choices = [r for r in rows if r['kind'] == label]
    if not choices:
        return []
    assert len(choices) == 4
    return [all(r['tracks'][key]['swap_success'] for r in choices[i:i+2]) for i in (0, 2)]


def cases_for(work, extra, small):
    if small:
        selection = list(map(__import__('json').loads, (PILOT / 'selection-final.jsonl').read_text().splitlines()))
        return [{'id': f'train-{i+1:03}', 'kind': 'small', 'scene': f'T{n+1}', 'text': selection[i]['text'],
                 'training_index': i} for n, i in enumerate(read_json(work/'small.json')['indices'])]
    original = read_json(PILOT/'new/generation.json')['rows']
    assert [r['id'] for r in original] == [f'{i:04}' for i in range(1, 10)] + ['new-1', 'new-2'] + [f'probe-{i}' for i in range(1, 5)]
    rows = [{k: r[k] for k in ('id','kind','scene','text')} for r in original]
    for r, pair in zip(rows[-4:], [('北京','上海'),('上海','北京'),('门','灯'),('灯','门')], strict=True):
        r['swap'] = pair
    frozen = read_json(work/'eval-private.json')
    rows.extend(frozen['covered'])
    if extra:
        assert len(frozen['extra']) == 12 and len({r['scene'] for r in frozen['extra']}) >= 4
        rows.extend(frozen['extra'])
    return rows


def load_and_verify(work, route, seed, arm, cfg, vocab):
    run = work / f'{route}-{seed}-{arm}'
    if route == 'discrete' and arm == 'candidate':
        from discrete_study import load
        model_kind = 'new'
    else:
        from train_pair_study import load
        model_kind = 'old' if route == 'legacy' else 'new'
    receipt = read_json(run/'text-1200.json')
    end = read_json(run/'exit.json')
    assert end['status'] == 'completed' and end['step'] == receipt['step'] == 1200
    assert c.file_sha256(run/'text-1200.pt') == receipt['sha256']
    import json
    metrics = list(map(json.loads, (run/'metrics.jsonl').read_text().splitlines()))
    assert [m['step'] for m in metrics] == list(range(1,1201))
    trace = [(m['indices'],m['lr']) for m in metrics]
    if route != 'small':
        assert all(len(i)==6 and len(set(i))==6 and min(i)>=0 and max(i)<160 for i,_ in trace)
        assert {j for i,_ in trace for j in i} == set(range(160))
    return load(run,cfg,vocab), model_kind, trace, receipt['sha256']


@torch.inference_mode()
def evaluate(work, route, seed, extra, legacy):
    work = private_dir(work)
    out = work/f'score-{route}-{seed}'
    out.mkdir(mode=0o700)
    small = route == 'small'
    cfg, vocab, parent = context()
    rows = cases_for(work, extra, small)
    arms = {'control': load_and_verify(work,route,seed,'control',cfg,vocab),
            'candidate': load_and_verify(work,route,seed,'candidate',cfg,vocab)}
    if legacy:
        assert not small
        arms['legacy'] = load_and_verify(work,'legacy',seed,'control',cfg,vocab)
    assert all(a[2]==arms['control'][2] for a in arms.values())
    if small:
        selected = sorted(r['training_index'] for r in rows)
        assert all(set(batch)==set(selected) for batch,_ in arms['control'][2])
    write_json(out/'protocol.json', {'route':route,'seed':seed,'checkpoints':{k:a[3] for k,a in arms.items()},
                                     'evaluate': [r['id'] for r in rows], 'trace': 'same ordered batches and actual learning rate',
                                     'manifest_sha256': None if small else c.file_sha256(work/'eval-private.json')})
    dec,voc=previous.load_voc_and_decoder()
    asr,pin=asr_from_pilot()
    audio=out/'audio'; audio.mkdir(mode=0o700)
    public, private = [], []
    for row in rows:
        key,text=row['id'],row['text']
        reference=c.normalize_text(text)
        tracks={}
        for name,(model,kind,_,_) in arms.items():
            y,n,info=predict(model,kind,text,vocab)
            tracks[name]=previous.render(dec,voc,y,n,audio/f'{key}-{name}.wav')|info
        # Text-only results above do not receive reference length or features.
        # Diagnostics use a common proportional allocation from the frozen parent.
        fixed_loss={}
        if (row['kind']=='dev' and tracks['control']['unknown']==0) or small:
            if small:
                ref=cfg['rows'][row['training_index']][1].float().unsqueeze(0)
            else:
                ref=cfg['dev_targets'][int(key)-1].float().unsqueeze(0)
            _,_,info=predict(parent,'new',text,vocab)
            n=ref.size(1)
            common=frame_counts(info['predicted_durations'],n)
            ids=torch.tensor([vocab.encode(text)]); lens=torch.tensor([ids.shape[1]])
            reference_delta=ref.diff(dim=1)
            for name,(model,kind,_,_) in arms.items():
                if kind!='new':
                    continue
                h,prototype,_=model.encode(ids,lens)
                y=at_counts(model,h,prototype,common)
                diagnostic=name+'_fixed'
                tracks[diagnostic]=previous.render(dec,voc,y,n,audio/f'{key}-{diagnostic}.wav')
                span=torch.repeat_interleave(torch.arange(len(common)),torch.tensor(common))
                mask=span[1:]==span[:-1]
                fixed_loss[name]=float((y.diff(dim=1)-reference_delta).abs()[:,mask].mean()) if bool(mask.any()) else None
        hypot=dict(zip(tracks,recognize(out,asr,list(tracks.values())),strict=True))
        scores={}
        for k,text_out in hypot.items():
            s=c.edit_counts(reference,text_out)|{p:tracks[k][p] for p in ('frames','seconds','sha256')}
            if k in arms:
                s|={p:tracks[k][p] for p in ('unknown','hit_limit')}
                if 'swap' in row:
                    target,other=row['swap']; s['swap_success']=target in text_out and other not in text_out
            scores[k]=s
        public.append({'id':key,'scene':row['scene'],'kind':row['kind'],'n':len(reference),'tracks':scores,'fixed_delta_l1':fixed_loss})
        private.append({'id':key,'reference':text,'recognitions':hypot})
        print(key,{k:s['edit_distance'] for k,s in scores.items()},flush=True)
    report={'status':'completed','route':route,'seed':seed,'asr':pin,'cases':public,
            'checkpoints':{k:a[3] for k,a in arms.items()},'trace_matched':True}
    if not small:
        dev=[r for r in public if r['kind']=='dev']
        core=[r for r in public if r['kind'] in ('dev','new','probe')]
        headline=check_gate(dev,'control','candidate')
        assert len(dev)==9 and len(headline['scenes'])==4 and headline['control']['characters']==148
        probe={k:swaps_for(public,k,'probe') for k in arms}
        cover={k:swaps_for(public,k,'covered') for k in arms}
        same_unknown=all(r['tracks']['candidate']['unknown']==r['tracks']['control']['unknown'] for r in public)
        no_caps=all(not r['tracks']['candidate']['hit_limit'] for r in public)
        report|={'nine':headline,'new':{k:stat([r for r in public if r['kind']=='new'],k) for k in arms},
                 'probes':probe,'covered':cover,'same_unknown':same_unknown,'no_caps':no_caps,
                 'screen_pass':headline['gain']>=15 and headline['regressed_scenes']<=1 and same_unknown and no_caps}
        if legacy:
            old_gate=check_gate(dev,'legacy','candidate')
            original_unknown=all(r['tracks']['candidate']['unknown']==r['tracks']['legacy']['unknown'] for r in core)
            original_caps=all(not r['tracks']['candidate']['hit_limit'] for r in core)
            report|={'legacy_nine':old_gate,'original_expand_pass':headline['candidate']['edits']<=111 and
                      old_gate['gain']>=15 and old_gate['regressed_scenes']<=1 and original_unknown and original_caps and all(probe['candidate'])}
        if extra:
            extra_rows=[r for r in public if r['kind']=='extra']
            ext=check_gate(extra_rows,'control','candidate')
            ext['pass']=10*ext['gain']>=ext['control']['characters'] and len(ext['scenes'])-ext['regressed_scenes']>=3
            report|={'extra':ext,'replication_pass':report['screen_pass'] and ext['pass']}
    else:
        report['small']={k:stat(public,k) for k in arms}
    write_json(out/'recognitions-private.json',private)
    write_json(out/'scores.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path); p.add_argument('route',choices=['timing','delta','discrete','small']); p.add_argument('seed',type=int)
    p.add_argument('--extra',action='store_true'); p.add_argument('--legacy',action='store_true')
    args=p.parse_args()
    evaluate(args.work,args.route,args.seed,args.extra,args.legacy)
