"""Frozen history diagnostic: true history, generated history, and text dependence."""
import argparse
from pathlib import Path

from common import (ROOT, PILOT, asr_from_pilot, c, context, frame_counts, predict,
                    previous, private_dir, read_json, recognize, torch, write_json)
from frame_history import FrameHistory
from run_trial import model_for

SOURCE=ROOT/'实验/四句学习-task21-5XOuOS/history/text-10000.pt'
SOURCE_SHA='7df5c2e0699fe5ed539002efbacaeb01bc542c4ea9761e4a057f1b7d2d76123b'
EXPANDED=ROOT/'实验/字音扩量-task21-ncZLmW'


def inputs():
    small,_,_=context()
    audit=read_json(EXPANDED/'prepared.json')
    assert c.file_sha256(EXPANDED/'targets.pt')==audit['cache_sha256']
    cfg=torch.load(EXPANDED/'targets.pt',map_location='cpu',weights_only=True)
    words=previous.TextVocabulary(cfg['vocab'])
    assert c.file_sha256(SOURCE)==SOURCE_SHA
    saved=torch.load(SOURCE,map_location='cpu',weights_only=True)
    assert saved['step']==10000
    net=FrameHistory(model_for('new',cfg,words)).eval()
    net.load_state_dict(saved['state'],strict=True)
    cases=read_json(EXPANDED/'eval-private.json')
    return cfg,words,net,small['dev_targets'],cases


@torch.inference_mode()
def main(work):
    work=private_dir(work)
    cfg,words,net,dev_targets,cases=inputs()
    write_json(work/'diagnostic-protocol.json',{'source_sha256':SOURCE_SHA,'cases':[r['id'] for r in cases[:9]],
                'fixed_counts':'predicted per-token counts scaled to reference total, shared between teacher/free/shuffle',
                'teacher_rescue':'at least15 fewer edits than fixed free',
                'shuffle':'reverse non-punctuation text tokens, keep duration and punctuation positions; diagnostic only'})
    dec,voc=previous.load_voc_and_decoder(); asr,pin=asr_from_pilot()
    folder=work/'diagnostic-audio'; folder.mkdir(mode=0o700)
    public=[]; private=[]
    for i,row in enumerate(cases[:9]):
        torch.set_num_threads(5)
        target=dev_targets[i].float()[None]
        ids=words.encode(row['text']); tokens=torch.tensor([ids]); lengths=torch.tensor([len(ids)])
        y,n,meta=predict(net,'new',row['text'],words)
        assert not meta['unknown'] and not meta['hit_limit']
        counts=frame_counts(meta['predicted_durations'],target.size(1)); durations=torch.tensor([counts])
        h,p,_=net.encode(tokens,lengths); normalized=(target-net.center)/net.scale
        free,fl=net.render_frames(h,p,durations,target.size(1))
        teacher,tl=net.render_frames(h,p,durations,target.size(1),target=normalized)
        from train_pair_study import pause
        speech=[j for j,k in enumerate(ids) if not pause(words.tokens[k])]
        reversed_ids=ids.copy()
        for a,b in zip(speech,reversed(speech),strict=True): reversed_ids[a]=ids[b]
        assert reversed_ids!=ids
        hh,pp,_=net.encode(torch.tensor([reversed_ids]),lengths)
        shuffle,sl=net.render_frames(hh,pp,durations,target.size(1),target=normalized)
        assert torch.equal(fl,tl) and torch.equal(fl,sl)
        prev=torch.cat((target[:,:1],target[:,:-1]),dim=1)
        tensors={'pure':y,'fixed_free':free*net.scale+net.center,'teacher':teacher*net.scale+net.center,
                 'teacher_wrong_text':shuffle*net.scale+net.center,'previous_copy':prev,'reference':target}
        tracks={k:previous.render(dec,voc,v,v.size(1),folder/f'{row["id"]}-{k}.wav') for k,v in tensors.items()}
        torch.set_num_threads(2); heard=dict(zip(tracks,recognize(work,asr,list(tracks.values())),strict=True))
        ref=c.normalize_text(row['text'])
        scores={k:c.edit_counts(ref,v) for k,v in heard.items()}
        errors={k:float((v-normalized).abs().mean()) for k,v in [('free',free),('teacher',teacher),('wrong_text',shuffle)]}
        errors['previous_copy']=float(((prev-net.center)/net.scale-normalized).abs().mean())
        public.append({'id':row['id'],'scene':row['scene'],'chars':len(ref),'scores':scores,'errors':errors,
                       'teacher_text_distance':float((teacher-shuffle).abs().mean()),'counts':counts})
        private.append({'id':row['id'],'reference':row['text'],'recognitions':heard})
        print(row['id'],{k:v['edit_distance'] for k,v in scores.items()},errors,flush=True)
    totals={k:sum(x['scores'][k]['edit_distance'] for x in public) for k in public[0]['scores']}
    report={'status':'completed','source_sha256':SOURCE_SHA,'asr':pin,'cases':public,'totals':totals,
           'teacher_rescue':totals['fixed_free']-totals['teacher']>=15,
           'wrong_text_extra_edits':totals['teacher_wrong_text']-totals['teacher']}
    write_json(work/'diagnostic.json',report);write_json(work/'diagnostic-private.json',private)
    print(totals,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path)
    main(p.parse_args().work)
