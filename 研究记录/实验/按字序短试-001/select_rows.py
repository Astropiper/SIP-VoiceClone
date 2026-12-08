import argparse, hashlib, importlib.metadata, json, os, sys, unicodedata
from pathlib import Path
import numpy as np
import soundfile as sf
import sherpa_onnx

ROOT=Path('/data/wsl/语音信息合成')
OLD=ROOT/'实验/第二步文字接续-PoBen5'
CACHE=ROOT/'实验/细标时对照-TnFFoA/文字复核-3UGcxA/model'
POOL=OLD/'develop-001/selected.jsonl'
TEXTS=('今天我们去北京。','今天我们去上海。','请把门打开。','请把灯打开。')

def norm(text):
    return ''.join(c for c in unicodedata.normalize('NFKC',text) if not c.isspace() and not unicodedata.category(c).startswith('P'))

def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1): row.append(min(row[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev[-1]

def main(work, supplement):
    os.umask(0o077)
    assert importlib.metadata.version('sherpa-onnx')=='1.12.26'
    def sha(p):
        with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
    assert sha(POOL)=='9401e441e3f12f53169103a40725ca41b71f8316e3b0dc91075c2f80b8f759fc'
    assert sha(CACHE/'model.int8.onnx')=='c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51'
    t=(CACHE/'tokens.txt').read_bytes()
    assert hashlib.sha1(f'blob {len(t)}\0'.encode()+t).hexdigest()=='2cfc92fc2ff26aaa690b7c01fd96b41109413881'
    pool=[json.loads(l) for l in POOL.read_text().splitlines()]; assert len(pool)==1536
    model=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(CACHE/'model.int8.onnx'),tokens=str(CACHE/'tokens.txt'),num_threads=2,language='zh',use_itn=False,provider='cpu')
    selected=[]; audit=[]
    held=list(map(norm,TEXTS+('今天我们先说第一件事。','如果明天下雨，我们就改天再见。')))
    start, stop = 0, 384
    if supplement:
        start, stop = 384, 512
        assert (work/'screen.exit').read_text().strip()=='2'
        audit=json.loads((work/'screen-private.json').read_bytes())
        assert len(audit)==384 and all(a['pool_position']==i and a['audio_sha256']==r['sha256']
            for i,(a,r) in enumerate(zip(audit,pool[:384],strict=True),1))
        selected=[pool[a['pool_position']-1] for a in audit if a['status']=='accepted']
        assert len(selected)==147 and selected==[json.loads(l) for l in (work/'selection.jsonl').read_text().splitlines()]
    for i,r in enumerate(pool[start:stop],start+1):
        text=norm(r['text']); recognized=None
        assert r['music_evidence']=='machine_not_detected' and '封存' not in r['source']+r['audio']
        if i in (18,21): reason='manual_calibration_clip'
        elif not text or any(not unicodedata.name(ch,'').startswith('CJK UNIFIED IDEOGRAPH') for ch in text): reason='not_all_han'
        elif any(distance(text,v)<=max(1,len(v)//5) for v in held): reason='probe_near_duplicate'
        else:
            path=Path(r['audio']).resolve(strict=True); assert path.is_relative_to((ROOT/'实验/全库训练数据-001/train-A-all').resolve())
            assert sha(path)==r['sha256']
            audio,sr=sf.read(path,dtype='float32'); assert sr==16000 and audio.ndim==1 and np.isfinite(audio).all()
            stream=model.create_stream(); stream.accept_waveform(sr,audio); model.decode_stream(stream)
            recognized=stream.result.text; reason='accepted' if norm(recognized)==text else 'transcript_mismatch'
        if reason=='accepted': selected.append(r)
        audit.append({'pool_position':i,'audio_sha256':r['sha256'],'reference':r['text'],'recognized':recognized,'status':reason})
        if i%32==0: print(f'checked {i}: selected {len(selected)}',flush=True)
        if len(selected)==160: break
    if supplement:
        with (work/'supplement-private.json').open('x') as f: json.dump(audit[start:],f,ensure_ascii=False)
        if len(selected)==160:
            with (work/'selection-final.jsonl').open('x') as f:
                f.writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in selected)
        print(json.dumps({'count':len(selected),'considered':len(audit),'scenes':len({r['source'] for r in selected})}),flush=True)
        return 0 if len(selected)==160 else 2
    with (work/'screen-private.json').open('x') as f: json.dump(audit,f,ensure_ascii=False)
    with (work/'selection.jsonl').open('x') as f: f.writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in selected)
    print(json.dumps({'count':len(selected),'considered':len(audit),'scenes':len({r['source'] for r in selected})}),flush=True)
    return 0 if len(selected)==160 else 2

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('work',type=Path); ap.add_argument('--supplement',action='store_true')
    a=ap.parse_args(); raise SystemExit(main(a.work.resolve(strict=True),a.supplement))
