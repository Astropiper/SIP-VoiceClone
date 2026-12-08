"""Execute the fixed transcript filter pilot without exporting timing labels."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import unicodedata
import wave


ORDER = ('A04', 'A01', 'A02', 'A03', 'A05', 'A06')
PINS = {
    'fixed/cases.json': '44cef26cfdbc6298fff9f77e349bb2e12d7a0a21331174a3f31a9373adb4d53c',
    'mfa-raw.json': '39840407a7ac43475352b053ba15b091a27d4efccebaaae3e42e9a51ee555e88',
    '校验索引.json': 'fa8ccb87a8c79f8fa59b7d8258d3583ab6b24b6aea173227db1a48d65014d7ca',
    'A01': '8782ab5208d5d20e938738a3dd18b1dc956d9563f1abda96b572f1dce83fa894',
    'A02': '5eddd39e1b9f48fb7ac3edfab35a1b0c85b9f33dda57aa38e5ccc829a8be2d4a',
    'A03': 'ae94565892223a704341307b2df1c43e2aed8ed2f069cef9496dc8df8b2aa6d7',
    'A04': 'ab6c43ce11dad585c2c1db2633bc1256f6865ed710d6af92ec3c11f1448882cf',
    'A05': 'eaf077fdb96876c22c68110ed4e0acacab5c304a50c2c7473aba0f86d86e5da0',
    'A06': '18b733a16887896680cae8cdbc7b42e764f28d5f2ba26063441b6c0fa89dfab1',
}
MODEL_SHA = 'c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51'
TOKEN_BLOB = '2cfc92fc2ff26aaa690b7c01fd96b41109413881'
MODEL_REV = '2365baeacb507f821a0c8120fcee3d484dba7a07'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, pin):
    raw = path.read_bytes()
    if digest(raw) != PINS[pin]:
        raise ValueError(f'冻结文件摘要不符: {pin}')
    return json.loads(raw, parse_float=Decimal)


def store(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def normalize(s):
    return ''.join(c for c in unicodedata.normalize('NFKC', s)
                   if not c.isspace() and not unicodedata.category(c).startswith('P'))


def edits(ref, hyp):
    # One minimal path, with substitutions preferred when distances tie.
    n, m = len(ref), len(hyp)
    d = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): d[i][0] = i
    for j in range(m+1): d[0][j] = j
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(ref[i-1]!=hyp[j-1]))
    ops=[]; i,j=n,m
    while i or j:
        if i and j and d[i][j]==d[i-1][j-1]+(ref[i-1]!=hyp[j-1]):
            if ref[i-1]!=hyp[j-1]:
                ops.append({'op':'replace','position':i,'ref':ref[i-1],'hyp':hyp[j-1]})
            i-=1; j-=1
        elif i and d[i][j]==d[i-1][j]+1:
            ops.append({'op':'delete','position':i,'ref':ref[i-1]}); i-=1
        else:
            ops.append({'op':'insert','after_position':i,'hyp':hyp[j-1]}); j-=1
    ops.reverse()
    assert len(ops)==d[n][m]
    return ops


def load_fixed(base):
    packet = base/'人工标注-w051ifmr'
    index = pinned(packet/'校验索引.json', '校验索引.json')
    cases = {r['id']:r for r in pinned(base/'fixed/cases.json', 'fixed/cases.json')}
    raw = pinned(base/'mfa-raw.json', 'mfa-raw.json')
    fixed={}
    assert index['calibration_only'] is True and (base/'mfa-run.exit').read_text().strip()=='0'
    for r in index['clips']:
        label = r['label']; c = cases[r['id']]
        record = pinned(packet/'机器起止复听'/(label+'.json'), label)
        spans = raw[r['id']]['spans']
        assert not raw[r['id']].get('error') and c['variant']=='base' and c['sha256']==r['sha256']
        assert record['source']=='guided_listening_mfa_not_independent'
        assert [[str(i), char, str(l), str(h)] for i,(l,h,char) in enumerate(spans,1)] == record['machine_rows']
        assert ''.join(s[2] for s in spans)==c['text'] and len(spans)==len(record['decisions'])==r['n_char']
        judgements = Counter('wrong' if v in ('start','end','both') else v for v in record['decisions'])
        assert set(judgements)<= {'correct','wrong','uncertain'}
        wave_path = packet/'标注包'/(label+'.wav')
        assert digest(wave_path.read_bytes())==r['sha256']
        fixed[label] = (r, c['text'], wave_path, dict(judgements))
    assert set(fixed)==set(ORDER) and sum(len(x[1]) for x in fixed.values())==120
    return fixed


def recognize(work, fixed, labels):
    import numpy as np
    import sherpa_onnx

    weights=work/'model/model.int8.onnx'; tokens=work/'model/tokens.txt'
    with weights.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==MODEL_SHA
    vocab=tokens.read_bytes()
    assert hashlib.sha1(f'blob {len(vocab)}\0'.encode()+vocab).hexdigest()==TOKEN_BLOB
    version=importlib.metadata.version('sherpa-onnx')
    assert version=='1.12.26'
    model=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(weights), tokens=str(tokens),
            num_threads=2, language='zh', use_itn=False, provider='cpu', debug=False)
    for label in labels:
        row, ref, wav, _ = fixed[label]
        with wave.open(str(wav),'rb') as f:
            assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,16000)
            data=np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype('float32')/32768
        try:
            stream=model.create_stream()
            stream.accept_waveform(16000,data)
            model.decode_stream(stream)
            heard=stream.result.text
            error=None if normalize(heard) else 'empty_transcript'
        except Exception as exc:
            heard=None; error='decode_'+type(exc).__name__
        ops=edits(normalize(ref),normalize(heard)) if not error else []
        result={'label':label, 'audio_sha256':row['sha256'], 'model_sha256':MODEL_SHA,
                'model_revision':MODEL_REV,'runtime_version':version,'reference':ref,'recognized':heard,
                'error':error,'edits':ops}
        store(work/(label+'-private.json'),result)
        print(json.dumps(case_stats(result, fixed[label])),flush=True)


def case_stats(result, item):
    row, ref, _, judgements = item
    assert (result['label'],result['audio_sha256'],result['reference'],result['model_sha256'],result['model_revision']) == (
             row['label'],row['sha256'],ref,MODEL_SHA,MODEL_REV)
    error=result['error']
    ops=result['edits']
    if not error:
        assert normalize(ref)==ref and ops==edits(ref,normalize(result['recognized']))
    n=len(ref); k=len(ops)
    return {'label':row['label'],'score_n':n,'error':error,'edits':None if error else k,
            'edit_locations':[{x:y for x,y in e.items() if x in ('op','position','after_position')} for e in ops],
            'main':'asr_failed' if error else 'hold' if k>=2 or 10*k>n else 'keep',
            'exact':'asr_failed' if error else 'hold' if k else 'keep',
            'listening':judgements}


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('a04','others','score'))
    p.add_argument('work', type=Path)
    args=p.parse_args(); work=args.work.resolve(strict=True)
    fixed=load_fixed(work.parent)
    if args.stage=='a04':
        recognize(work,fixed,ORDER[:1]); return
    if not (work/'A04-private.json').is_file():
        raise ValueError('A04 须先单独跑完')
    if args.stage=='others':
        recognize(work,fixed,ORDER[1:]); return
    rows=[case_stats(json.loads((work/(l+'-private.json')).read_bytes()),fixed[l]) for l in ORDER]
    totals={}
    for mode in ('unfiltered','main','exact'):
        report={}
        for key in ('keep','hold','asr_failed'):
            group=[r for r in rows if ('keep' if mode=='unfiltered' else r[mode])==key]
            tally=Counter({'correct':0,'wrong':0,'uncertain':0})
            for r in group: tally.update(r['listening'])
            report[key]={'clips':len(group),'words':sum(tally.values()),'listening':dict(tally),
                         'clips_without_flag_or_uncertainty':sum(r['listening'].get('correct')==r['score_n'] for r in group)}
        totals[mode]=report
    summary={'status':'completed','model':'SenseVoiceSmall int8','model_revision':MODEL_REV,'clips':rows,'totals':totals,
             'human_evidence':'guided_listening_not_independent_boundary_reference'}
    store(work/'summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
