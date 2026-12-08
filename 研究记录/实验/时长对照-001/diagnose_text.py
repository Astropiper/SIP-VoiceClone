"""Diagnostic only: frozen text model, correct/reordered text and real/self prefixes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

import torch

ROOT = Path('/data/wsl/语音信息合成')
OLD = ROOT/'实验/第二步文字接续-PoBen5'
CK = OLD/'develop-001/text-1600.pt'
CK_SHA = 'f521aefd87bb8021905e0c4e66bee1563da50c5ed37b1b4bf625abb45f163beb'
sys.path.insert(0, str(OLD))
import run_text as old


def wrong_ids(ids, vocab):
    slots = [i for i,t in enumerate(ids) if (vocab.tokens[t][-1:].isdigit() or vocab.tokens[t].startswith('en:'))]
    seq = [ids[i] for i in slots]
    rev = seq[::-1]
    if seq == rev:
        rev = seq[1:] + seq[:1]
    assert len(seq)>=2 and rev!=seq
    wrong = list(ids)
    for i, token in zip(slots, rev, strict=True):
        wrong[i] = token
    assert sorted(ids)==sorted(wrong) and len(ids)==len(wrong)
    return wrong


@torch.inference_mode()
def run(out):
    assert torch.version.cuda is None
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert old.tp.sha256_file(CK)==CK_SHA
    model,vocab=old.reload(CK)
    rows=old.manifest(old.old.DEV)
    assert len(rows)==9 and len({r['source'] for r in rows})==4
    old_run=json.loads((OLD/'develop-001/generation.json').read_bytes())
    assert old_run['checkpoint_sha256']==CK_SHA
    assert [r['id'] for r in old_run['rows'][:9]]==[f'{i:04}' for i in range(1,10)]
    names={k:f'S{i}' for i,k in enumerate(sorted({r['source'] for r in rows}),1)}
    hub=old.load_hub()
    summary=[]
    try:
        for i,r in enumerate(rows,1):
            assert '封存' not in (r['source']+r['audio'])
            correct=vocab.encode(r['text']); assert old.UNK_ID not in correct
            wrong=wrong_ids(correct,vocab)
            ids=torch.tensor([correct,wrong]); n=torch.tensor([len(correct)]*2)
            target=old.encode(hub,r,development=True).unsqueeze(0)
            n_frames=target.shape[1]; tm=torch.tensor([n_frames])
            y=model(ids,n,target.expand(2,-1,-1),tm.expand(2)).prediction
            generated=model.generate(ids[:1],n[:1],max_frames=old.CAP)
            pred=generated.features[0]
            previous=old_run['rows'][i-1]['tracks']['prediction']
            assert int(generated.lengths.item())==previous['frames'] and bool(generated.hit_limit.item())==previous['hit_limit']
            common=min(n_frames,len(pred)); first=min(50,common)
            ref=target[0,:common]
            def err(a,b): return float((a-b).abs().mean())
            summary.append({'case':f'{i:04}','scene':names[r['source']], 'target_frames':n_frames,
               'free_frames':len(pred),'common_frames':common,'hit_limit':previous['hit_limit'],
               'reordered_positions':sum(a!=b for a,b in zip(correct,wrong,strict=True)),
               'correct_real_prefix':err(y[0,:common],ref),'wrong_real_prefix':err(y[1,:common],ref),
               'correct_self_prefix':err(pred[:common],ref), 'correct_real_first50':err(y[0,:first],ref[:first]),
               'correct_self_first50':err(pred[:first],ref[:first]),
               'text_prediction_difference':err(y[0,:common],y[1,:common])})
    finally:
        hub.close()
    metrics=('correct_real_prefix','wrong_real_prefix','correct_self_prefix','correct_real_first50','correct_self_first50','text_prediction_difference')
    groups=defaultdict(list)
    for r in summary: groups[r['scene']].append(r)
    by_scene={key:{m:mean(row[m] for row in v) for m in metrics} for key,v in groups.items()}
    overall={m:mean(v[m] for v in by_scene.values()) for m in metrics}
    report={'status':'completed','checkpoint_sha256':CK_SHA,'manifest_sha256':old.old.PINS[old.old.DEV], 'matched_prefixes':len(summary),
            'overall':overall,'by_scene':by_scene,'cases':summary,
            'note':'Comparison uses common frames only. Wrong text is a token permutation with pause slots held. Free-running timing errors contribute to the larger error.'}
    with out.open('x') as stream: json.dump(report, stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps({'overall':overall,'cases':len(summary),'scenes':len(by_scene)},allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
