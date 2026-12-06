"""Existing four-case new timestamp pilot: real versus block-mean content preservation."""
import argparse
from pathlib import Path
from common import ROOT,PILOT,c,context,previous,private_dir,read_json,recognize,asr_from_pilot,torch,write_json


def average_ranges(features,ranges):
    y=features.clone();assigned=torch.zeros(len(y),dtype=torch.bool)
    for frames in ranges:
        if frames:
            assert not assigned[frames].any()
            assigned[frames]=True;y[frames]=features[frames].mean(0)
    # Gaps remain true features: this is explicitly an optimistic diagnostic.
    return y,int(assigned.sum())


def main(work):
    work=private_dir(work);small,_,_=context()
    expanded=ROOT/'实验/字音扩量-task21-ncZLmW'
    cfg=torch.load(expanded/'targets.pt',map_location='cpu',weights_only=True)
    dev=previous.manifest(previous.old.DEV)
    train=[__import__('json').loads(x) for x in (expanded/'training-private.jsonl').read_text().splitlines()]
    labels=read_json(ROOT/'实验/alignment-pilot-deliver/labels.json')
    assert len(labels)==4
    old=read_json(expanded/'allocation.json')['counts']
    dec,voc=previous.load_voc_and_decoder();asr,pin=asr_from_pilot();audio=work/'audio';audio.mkdir(mode=0o700)
    pub=[];private=[]
    for serial,label in enumerate(labels):
        split='train' if serial<2 else 'dev';i=serial%2
        row=(train if split=='train' else dev)[i]
        x=(cfg['rows'][i][1] if split=='train' else small['dev_targets'][i]).float()
        if split=='train':counts=old[i]
        else:
            # Original candidate's approximate alignment, not a gold timing baseline.
            from train_pair_study import allocate
            ids=torch.tensor([previous.TextVocabulary(cfg['vocab']).encode(row['text'])]);n=torch.tensor([ids.size(1)])
            from run_trial import model_for
            m=model_for('new',cfg,previous.TextVocabulary(cfg['vocab']));m.load_state_dict(torch.load(expanded/'text-00000.pt',map_location='cpu',weights_only=True)['state'])
            _,p,_=m.encode(ids,n);counts=m.align(p,((x-m.center)/m.scale)[None],n,torch.tensor([len(x)]))[0].tolist()
        oldmean=torch.cat([b.mean(0).expand_as(b) for b in x.split(counts)])
        ranges=[t['frames'] for t in label['token_frames'] if t.get('mapped')]
        flattened=[f for part in ranges for f in part]
        valid=label['positive_durations'] and label['non_overlapping'] and len(set(flattened))==len(flattened)
        assigned=0
        tensors={'reference':x,'old_mean':oldmean}
        if valid:
            newmean,assigned=average_ranges(x,ranges)
            tensors['new_mean_true_gaps']=newmean
        tracks={k:previous.render(dec,voc,y[None],len(y),audio/f'{serial}-{k}.wav') for k,y in tensors.items()}
        hyps=dict(zip(tracks,recognize(work,asr,list(tracks.values())),strict=True));ref=c.normalize_text(row['text'])
        scores={k:c.edit_counts(ref,h)['edit_distance'] for k,h in hyps.items()}
        pub.append({'id':serial,'split':split,'chars':len(ref),'scores':scores,'assigned_frames':assigned,'frames':len(x),
                    'positive_durations':label['positive_durations'],'training_label_eligible':valid})
        private.append({'id':serial,'reference':row['text'],'recognitions':hyps})
        print(pub[-1],flush=True)
    write_json(work/'scores.json',{'status':'completed','asr':pin,'cases':pub,'optimistic_gaps_true':True})
    write_json(work/'transcripts-private.json',private)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);main(p.parse_args().work)
