"""Text-only selection of complete, training-derived pronunciation trajectories."""
import argparse
from collections import defaultdict
from pathlib import Path

from common import ROOT,c,context,previous,private_dir,read_json,recognize,asr_from_pilot,torch,write_json

EXPANDED=ROOT/'实验/字音扩量-task21-ncZLmW'


def select_units(tokens,library,center,scale):
    from train_pair_study import pause
    groups=defaultdict(list)
    for i,row in enumerate(library):groups[row['token']].append(i)
    missing=[t for t in tokens if not pause(t) and not groups[t]]
    if missing:return None,missing
    voiced=[t for t in tokens if not pause(t)]
    # Keep equally sized bounded candidate sets; order derives solely from training input.
    candidates=[groups[t][:32] for t in voiced]
    if not candidates:return None,['no_spoken_units']
    vals=torch.zeros(len(candidates[0])); parents=[]
    for j in range(1,len(candidates)):
        ends=torch.stack([(library[k]['features'][-1]-center)/scale for k in candidates[j-1]])
        starts=torch.stack([(library[k]['features'][0]-center)/scale for k in candidates[j]])
        cost=torch.cdist(ends,starts).square()/len(center)
        current,back=(vals[:,None]+cost).min(0)
        parents.append(back);vals=current
    chosen=[int(vals.argmin())]
    for back in reversed(parents):chosen.append(int(back[chosen[-1]]))
    chosen=list(reversed(chosen))
    pieces=[];durations=[];selection=[];cursor=0
    # A punctuation is represented by its own two-frame pause; no recording input.
    for t in tokens:
        if pause(t):
            pieces.append(center[None].expand(2,-1));durations.append(2);selection.append(None)
        else:
            item=library[candidates[cursor][chosen[cursor]]]
            pieces.append(item['features'].float());durations.append(len(item['features']));selection.append(item['source']);cursor+=1
    return {'features':torch.cat(pieces),'durations':durations,'selection':selection},[]


def main(work,library):
    work=private_dir(work);cfg,vocab,_=context()
    path=library/'library.pt';audit=read_json(library/'library.json');assert c.file_sha256(path)==audit['library_sha256']
    data=torch.load(path,map_location='cpu',weights_only=True);units=data['units']
    cases=read_json(EXPANDED/'eval-private.json')
    from tts.text import tokenize_text
    choices=[];miss={}
    for row in cases:
        out,missing=select_units(tokenize_text(row['text']),units,cfg['center'],cfg['scale'])
        if missing:miss[row['id']]=missing
        choices.append(out)
    if miss:
        write_json(work/'missing.json',{'status':'missing_units','missing':miss,'library':audit['library_sha256']})
        print('missing library types', {k:len(v) for k,v in miss.items()},flush=True)
        return
    dec,voc=previous.load_voc_and_decoder();asr,pin=asr_from_pilot()
    folder=work/'audio';folder.mkdir(mode=0o700)
    tracks=[]
    for row,choice in zip(cases,choices,strict=True):
        x=choice['features'];assert len(x)<previous.CAP
        tracks.append(previous.render(dec,voc,x[None],len(x),folder/f"{row['id']}.wav"))
    torch.set_num_threads(2);heard=recognize(work,asr,tracks)
    public=[];private=[]
    for row,choice,track,text in zip(cases,choices,tracks,heard,strict=True):
        ref=c.normalize_text(row['text']);scores=c.edit_counts(ref,text)
        if 'swap' in row:
            a,b=row['swap'];scores['swap_success']=a in text and b not in text
        public.append({k:row[k] for k in ('id','kind','scene')}|{'chars':len(ref),'scores':scores,'frames':track['frames'],'seconds':track['seconds'],'sha256':track['sha256']})
        private.append({'id':row['id'],'ref':ref,'heard':text,'selection':choice['selection']})
    dev=[r for r in public if r['kind']=='dev']
    pair={kind:[all(r['scores']['swap_success'] for r in [x for x in public if x['kind']==kind][i:i+2]) for i in (0,2)] for kind in ('probe','covered')}
    summary={'status':'completed','library':audit,'asr':pin,'cases':public,'dev_edits':sum(r['scores']['edit_distance'] for r in dev),
         'new_edits':sum(r['scores']['edit_distance'] for r in public if r['kind']=='new'),'pairs':pair,
         'scenes':{s:sum(r['scores']['edit_distance'] for r in dev if r['scene']==s) for s in sorted({r['scene'] for r in dev})}}
    write_json(work/'scores.json',summary);write_json(work/'transcripts-private.json',private)
    print({k:summary[k] for k in ('dev_edits','new_edits','pairs','scenes')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('library',type=Path);a=p.parse_args()
    main(a.work,a.library)
