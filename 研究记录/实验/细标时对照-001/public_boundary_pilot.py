"""Prepare fixed ManDi samples and score published corrected edges against two candidates."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

CORPUS = {
    'BEI_008': ('cc650a93afd9cf19afc9c13820491d48f100c51839d4e4e05a4fdda9cb9eb94f', '76ea620addcf5d302b33c5196f5362b0b92b1c9ffb3b90e2614714eb19b637f8', 'fb9b4a13bc724d180905a95c8eccfe7410a9a9cca63fd8825ffc9360d9cbaa24', '5c10fc0f82fd599e2d3c7a59f956a901b79a904f140abed548b3e00db927bae3'),
    'BEI_011': ('9bd884a19bea866bf2fb8145b7c9b5accb8c89542c22ea908c0c558f183a21b2', '5d65979e616ca8256049307f8bc73c01e624f0ad03ae29329150a2bde95bf7ff', 'b85805e636537696e51f45e6aa135390de9cdffca811d2092b6110d87e0c47fc', 'c8730bc11246386c63f3567b16fd683c51e38f82f1d9fa11ba126fec140341ba'),
    'BEI_015': ('2d2a7105b7508b8e55157d08557a1810ae11d18fc6fefaf082eeb304e66150cb', '82574b6124d99eae146b429ad2dca779b72c3bd81341737eebe8ac713d84b06b', '225368d43aefad6d2dbd81b6b4501cb37815b672aa6af950133989ae272593a9', '7dbdf619844a46d24d6a6213b48dabe24043b75ffefc515b26678e8891831db3'),
}
SKIP = {'', 'sil', 'sp', 'spn', '<eps>', '<unk>'}
EDGES = ('start', 'end')


def write_json(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def sonorant(label):
    key = label.lower().rstrip('012345')
    return key in {'m','n','ng','l','r','rr','w','j','y','ŋ','ɹ','ɻ'} or (
        bool(key) and all(c in 'aeiouyvüəɪʊɔɑɚɤɿʅæø' for c in key))


def close(a,b,limit):
    return abs(a-b) <= limit+1e-9


def prepare(work):
    from praatio import textgrid
    import soundfile as sf
    known={x.split()[0] for x in (work.parent/'mfa-assets/mandarin_china_mfa.dict').read_text().splitlines() if x.strip()}
    out=work/'corpus'
    out.mkdir(mode=0o700)
    sources=work/'source'
    cases=[]
    for speaker,pins in CORPUS.items():
        paths=[sources/(speaker+suffix) for suffix in ('.wav','.input.TextGrid','.original.TextGrid','.corrected.TextGrid')]
        for p,digest in zip(paths,pins,strict=True):
            assert hashlib.sha256(p.read_bytes()).hexdigest()==digest, p.name
        wav=paths[0]
        info=sf.info(wav); assert info.channels==1 and info.samplerate==44100
        g0,g1,g2=(textgrid.openTextgrid(str(p),includeEmptyIntervals=False) for p in paths[1:])
        assert all(close(g.maxTimestamp,info.duration,1/info.samplerate) for g in (g0,g1,g2))
        inp=[x for x in g0.getTier('silences').entries if x.label.strip().lower() not in SKIP]
        wm=[x for x in g1.getTier('silences - words').entries if x.label.strip().lower() not in SKIP]
        wh=[x for x in g2.getTier('silences - words').entries if x.label.strip().lower() not in SKIP]
        assert [w.label for w in inp]==[w.label for w in wm]==[w.label for w in wh], speaker
        phm=[x for x in g1.getTier('silences - phones').entries if x.label.strip().lower() not in SKIP]
        phh=[x for x in g2.getTier('silences - phones').entries if x.label.strip().lower() not in SKIP]
        parent=out/speaker; parent.mkdir(mode=0o700)
        def related(word, phones): return [p for p in phones if word.start <= (p.start+p.end)/2 <= word.end]
        def midpoint(i):
            if i==0: return 0.0
            if i==len(inp): return info.duration
            assert inp[i-1].end<=inp[i].start
            return (inp[i-1].end+inp[i].start)/2
        # No corrected boundaries used for the audio windows or transcript.
        for i in range(0,len(inp),4):
            j=min(i+4,len(inp)); a,b=[round(midpoint(k)*info.samplerate) for k in (i,j)]
            t0=a/info.samplerate
            name=f'{speaker}-{i+1:02}'
            text=''.join(w.label for w in inp[i:j]); assert len(text)==j-i
            refs=[]
            for old,new in zip(wm[i:j],wh[i:j],strict=True):
                p0,p1=related(old,phm),related(new,phh)
                row={'char':new.label,'start':new.start-t0,'end':new.end-t0,'human_changed_sonorant':[]}
                for side,k in (('start',0),('end',-1)):
                    if not p0 or not p1: continue
                    p,q=p0[k],p1[k]
                    ol,ne=getattr(old,side),getattr(new,side)
                    u,v=getattr(p,side),getattr(q,side)
                    if (p.label==q.label and sonorant(q.label) and not close(ol,ne,.004999999)
                            and not close(u,v,.004999999) and (ne-ol)*(v-u)>0
                            and close(ol,u,.005) and close(ne,v,.005)):
                        row['human_changed_sonorant'].append(side)
                refs.append(row)
            bad_dict=sorted({c for c in text if c not in known})
            row={'id':name,'speaker':speaker,'text':text,'utterance_offset_s':t0,'bad_dict':bad_dict,'references':refs}
            if not bad_dict:
                path=parent/(name+'.wav')
                with sf.SoundFile(str(wav)) as f:
                    f.seek(a); x=f.read(b-a,dtype='int16')
                assert len(x)==b-a
                tmp=work/'crop-44100.wav'
                sf.write(str(tmp),x,info.samplerate,subtype='PCM_16')
                try:
                    subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(tmp),'-ar','16000',str(path)],check=True)
                finally:
                    tmp.unlink()
                wavinfo=sf.info(path)
                assert wavinfo.samplerate==16000 and wavinfo.channels==1
                row.update({'seconds':wavinfo.duration,'file':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
                (parent/(name+'.lab')).write_text(' '.join(text)+'\n',encoding='utf-8')
            cases.append(row)
    write_json(work/'cases.json',cases)
    counts=Counter(r['speaker'] for c in cases for r in [c] for w in r['references'] for _ in w['human_changed_sonorant'])
    print(json.dumps({'clips':len(cases),'oov_clips':sum(bool(c['bad_dict']) for c in cases),'words':sum(len(c['text']) for c in cases),
                      'human_changed_sonorant_edges':dict(counts)}),flush=True)


def assess(work):
    import torch
    base=work.parent
    sys.path.insert(0,str(base)); sys.path.insert(0,str(base/'直接查边界-CY9Yoj'))
    from charsiu_pilot import build, EXPECTED_WEIGHTS
    from acoustic_boundary_pilot import acoustic_check
    assert torch.version.cuda is None
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    processor,model,_=build(base/'charsiu-assets')
    case_list=json.loads((work/'cases.json').read_bytes())
    pairs=[]; failures={}; invalid=[]; full_words=0; expected_primary=sum(len(w['human_changed_sonorant']) for c in case_list for w in c['references'])
    for case in case_list:
        name=case['id']; t=case['text']; src=case['speaker']; full_words+=len(t)
        if case['bad_dict']:
            failures[name]='oov'; continue
        f=work/'mfa-output'/src/(name+'.json')
        if not f.exists():
            failures[name]='no_mfa_export'; continue
        raw=json.loads(f.read_bytes()); tiers=[x for k,x in raw['tiers'].items() if k.endswith('words')]
        assert len(tiers)==1
        values=[r for r in tiers[0]['entries'] if r[2].strip().lower() not in SKIP]
        if ''.join(r[2] for r in values)!=t or len(values)!=len(t):
            failures[name]='word_mismatch'; continue
        wav=Path(case['file']); assert hashlib.sha256(wav.read_bytes()).hexdigest()==case['sha256']
        if any(a >= b or a < 0 or b > case['seconds']+.001 for a,b,_ in values):
            failures[name]='invalid_mfa_interval'; continue
        try:
            report=acoustic_check(t,wav,[(x,y) for x,y,_ in values],case['seconds'],processor,model)
        except AssertionError:
            failures[name]='unscored_candidate'; continue
        moved=[]
        for idx,(ref,span,proposal) in enumerate(zip(case['references'],values,report,strict=True),1):
            assert ref['char']==span[2]
            changes=[]
            for side,seen in zip(EDGES,span[:2],strict=True):
                pred=proposal[side]; move=pred.get('delta_ms',0) if pred['status']=='flag' else 0
                changes.append(seen+move/1000)
                pairs.append({'clip':name,'speaker':src,'position':idx,'side':side,'reference_ms':ref[side]*1000,
                              'before_ms':seen*1000,'after_ms':seen*1000+move,'applied_delta_ms':move,
                              'scorer_status':pred['status'],'human_changed_sonorant':side in ref['human_changed_sonorant']})
            moved.append(changes)
        for i,(a,b) in enumerate(moved):
            if not 0<=a<b<=case['seconds']+.001 or (i and moved[i-1][1]-a>1e-8):
                invalid.append({'clip':name,'position':i+1,'reason':'overlap_or_invalid_duration'})
    def describe(rows):
        a=[abs(p['before_ms']-p['reference_ms']) for p in rows]
        b=[abs(p['after_ms']-p['reference_ms']) for p in rows]
        changes=[p['applied_delta_ms']!=0 for p in rows]
        def summarize(x):
            return None if not x else {'median_ms':round(statistics.median(x),3),
                    'p90_ms':round(sorted(x)[math.ceil(len(x)*.90)-1],3),
                    'mean_ms':round(statistics.mean(x),3), 'within_25ms':sum(y<=25+1e-8 for y in x)}
        return {'n':len(rows),'speakers':len({r['speaker'] for r in rows}), 'moved':sum(changes),
                'before':summarize(a),'after':summarize(b),'towards':sum(y<x-1e-8 for x,y in zip(a,b)),
                'farther':sum(y>x+1e-8 for x,y in zip(a,b)),
                'in25_to_out':sum(x<=25+1e-8<y for x,y in zip(a,b)),
                'out25_to_in':sum(y<=25+1e-8<x for x,y in zip(a,b))}
    primary=describe([p for p in pairs if p['human_changed_sonorant']]); all_edges=describe(pairs)
    x,y=primary['before'],primary['after']
    decision=bool(primary['n']>=30 and primary['speakers']>=2 and x['median_ms']-y['median_ms']>=5
                  and y['p90_ms']<=x['p90_ms'] and x['within_25ms']>0
                  and 10*primary['in25_to_out']<=x['within_25ms'] and not invalid)
    summary={'public_corpus':'ManDi Beijing Word List 1; partial author-reviewed sonorant edges, not a fully hand-segmented corpus',
             'expected_clips':len(case_list),'expected_words':full_words,'author_changed_eligible_edges':expected_primary,
             'primary':primary,'by_side':{s:describe([p for p in pairs if p['human_changed_sonorant'] and p['side']==s]) for s in EDGES},
             'all_revised_tier_secondary':all_edges,'rejected_clip_reasons':failures,'invalid_proposed_words':len(invalid),
             'gate':decision,'model_sha256':EXPECTED_WEIGHTS}
    write_json(work/'paired_edges.json',pairs); write_json(work/'invalid_proposals.json',invalid); write_json(work/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','assess')); p.add_argument('work',type=Path)
    a=p.parse_args()
    (prepare if a.phase=='prepare' else assess)(a.work.resolve(strict=True))


if __name__=='__main__': main()
