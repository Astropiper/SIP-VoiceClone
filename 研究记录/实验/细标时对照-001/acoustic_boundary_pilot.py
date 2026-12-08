"""Score fixed MFA cuts with nearby acoustic evidence, without editing any labels."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch


ORDER = ('A06', 'A01', 'A02', 'A03', 'A04', 'A05')
THRESHOLD = math.log(2)


def candidate(cut, lower, upper, left, right, centers, probs, unknown):
    if left == right or left in unknown or right in unknown:
        reason = 'same_phone' if left == right and left not in unknown else 'unknown_phone'
        return {'status': 'unscored', 'reason': reason}
    p = int(np.searchsorted(centers, cut))
    best = (0.0, 0, 0)
    compared = False
    for delta in range(-100,101,10):
        if not delta or not lower <= cut+delta <= upper:
            continue
        q = int(np.searchsorted(centers,cut+delta))
        if p==q:
            continue
        compared = True
        a,b = (p,q) if q>p else (q,p)
        new,old = (left,right) if q>p else (right,left)
        score = float((probs[a:b,new]-probs[a:b,old]).sum())
        if score>best[0] or (score==best[0] and abs(delta)<abs(best[1])):
            best = (score,delta,b-a)
    if not compared:
        return {'status':'unscored','reason':'no_shiftable_frames'}
    score, delta, count = best
    mean = score/count if count else 0.0
    return {'status':'flag' if abs(delta)>=30 and mean>=THRESHOLD else 'clear',
            'delta_ms':delta,'average_log_score_gain':round(mean,6),'frames':count}


def acoustic_check(text, wav, spans, seconds, processor, model):
    phones, words = processor.get_phones_and_words(text)
    assert words == list(text) and all(phones)
    flat = processor.get_phone_ids(phones,append_silence=False)
    idx = np.r_[0,np.cumsum([len(x) for x in phones])]; assert idx[-1]==len(flat)
    first=[flat[i] for i in idx[:-1]]; last=[flat[i-1] for i in idx[1:]]
    sil=processor.sil_idx; unk={processor.processor.tokenizer.unk_token_id}
    audio=processor.audio_preprocess(str(wav),sr=16000).view(1,-1)
    with torch.inference_mode():
        probs=model(audio).logits.log_softmax(dim=-1)[0].numpy()
    assert np.isfinite(probs).all()
    stride,receptive=1,1
    for kernel, step in zip(model.config.conv_kernel, model.config.conv_stride,strict=True):
        receptive+=(kernel-1)*stride; stride*=step
    assert (receptive,stride)==(400,160) and len(probs)==1+(audio.numel()-receptive)//stride
    assert all(0<=v<probs.shape[1] for v in first+last+[sil])
    centers=(np.arange(len(probs))*stride+(receptive-1)/2)/16
    points=[tuple(round(v*1000) for v in seg) for seg in spans]
    end_ms=round(seconds*1000)
    result=[]
    for i,(left,right) in enumerate(points):
        previous=points[i-1] if i else (0,0)
        following=points[i+1] if i+1<len(points) else (end_ms,end_ms)
        prev_speech=i>0 and left-previous[1]<30
        next_speech=i+1<len(points) and following[0]-right<30
        start=candidate(left,previous[0]+10 if prev_speech else previous[1],right-10,
                        last[i-1] if prev_speech else sil,first[i],centers,probs,unk)
        stop=candidate(right,left+10,following[1]-10 if next_speech else following[0],
                       last[i],first[i+1] if next_speech else sil,centers,probs,unk)
        result.append({'position':i+1,'mfa_start_ms':left,'mfa_end_ms':right,'start':start,'end':stop})
    return result


def tally(rows):
    words=Counter(); sides=Counter(); mismatches=[]
    for row in rows:
        review=row['reference']
        marks={side for side in ('start','end') if row[side]['status']=='flag'}
        expected={'start','end'} if review=='both' else {review} if review in ('start','end') else set()
        truth = 'uncertain' if review=='uncertain' else 'wrong' if expected else 'correct'
        group = 'flag' if marks else 'not_scored' if all(row[s]['status']=='unscored' for s in ('start','end')) else 'not_flagged'
        words[(truth,group)]+=1
        for side in ('start','end'):
            side_truth='uncertain' if review=='uncertain' else 'wrong' if side in expected else 'correct'
            sides[(side_truth,row[side]['status'])]+=1
        if truth=='wrong' and not marks & expected:
            mismatches.append({'label':row['label'],'position':row['position'],'reference':review,'flagged_sides':sorted(marks)})
    def table(counter, names):
        return {t:{m:counter[(t,m)] for m in names} for t in ('correct','wrong','uncertain')}
    return {'word':table(words,('flag','not_flagged','not_scored')),
            'side':table(sides,('flag','clear','unscored')),'missed_expected_sides_on_words':mismatches}


def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('a06','others','score'))
    ap.add_argument('directory',type=Path)
    args=ap.parse_args(); work=args.directory.resolve(strict=True); base=work.parent
    sys.path.insert(0,str(base/'文字复核-3UGcxA')); sys.path.insert(0,str(base))
    from transcript_filter_pilot import load_fixed, pinned, store
    fixed=load_fixed(base)
    def read(label):
        p=work/(label+'.json'); data=json.loads(p.read_bytes())
        assert data['sha256']==fixed[label][0]['sha256'] and data['label']==label
        assert len(data['rows'])==len(fixed[label][1])
        return data['rows']
    if args.phase=='score':
        case_stats={label:tally(read(label)) for label in ORDER}
        all_stats=tally([row for label in ORDER for row in read(label)])
        t=all_stats['word']
        trustworthy=(case_stats['A06']['word']['wrong']['flag']>=2 and t['wrong']['flag']>=10 and t['correct']['flag']<=10)
        final={'status':'completed','pilot_gate':trustworthy,'basis':'guided listening, not independent boundaries',
               'totals':all_stats,'by_clip':case_stats}
        store(work/'summary.json',final)
        print(json.dumps({'pilot_gate':trustworthy,'A06':case_stats['A06'],'totals':all_stats}),flush=True)
        return
    if args.phase=='others': read('A06')
    assert torch.version.cuda is None
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    from charsiu_pilot import build, EXPECTED_WEIGHTS
    processor,model,_=build(base/'charsiu-assets')
    for label in ORDER[:1] if args.phase=='a06' else ORDER[1:]:
        entry,text,wav,_=fixed[label]
        reviewed=pinned(base/'人工标注-w051ifmr/机器起止复听'/(label+'.json'),label)
        spans=[(float(row[2]),float(row[3])) for row in reviewed['machine_rows']]
        rows=acoustic_check(text,wav,spans,float(entry['seconds']),processor,model)
        for row,ref in zip(rows,reviewed['decisions'],strict=True):
            row.update(label=label,reference=ref)
        store(work/(label+'.json'),{'label':label,'sha256':entry['sha256'],'model_sha256':EXPECTED_WEIGHTS,'rows':rows})
        print(label,json.dumps(tally(rows)),flush=True)


if __name__=='__main__':
    main()
