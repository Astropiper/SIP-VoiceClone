"""Build the expanded cache and lock the previous text-only evaluation."""
import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path

from common import (PILOT, ROOT, c, context, previous, private_dir, read_json,
                    torch, write_json)

PRIOR = ROOT/'实验/字音变化-task21-hBr9sV'
POOL = ROOT/'实验/第二步文字接续-PoBen5/develop-001/selected.jsonl'
POOL_SHA = '9401e441e3f12f53169103a40725ca41b71f8316e3b0dc91075c2f80b8f759fc'
PROBE_SHA = '01e5653d30b0467278bf90e87703732d62d94e35aa59d7cd768d94bfa5df2751'
PARENT_SHA = '71f829e019481a2cc6ce690446127c7434ee852069e479664eb3826f4edd0fa6'


def load_manifest(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]


def covered(vocab, rows):
    counts = [sum(i == previous.UNK_ID for i in vocab.encode(row['text'])) for row in rows]
    return sum(counts), sum(n > 0 for n in counts)


def main(work):
    work = private_dir(work)
    cfg, old_vocab, _ = context()
    assert c.file_sha256(POOL) == POOL_SHA
    probes = PRIOR/'eval-private.json'
    assert c.file_sha256(probes) == PROBE_SHA
    parent = PRIOR/'delta-21302-candidate/text-1200.pt'
    assert c.file_sha256(parent) == PARENT_SHA
    assert read_json(parent.with_suffix('.json')) == {'step':1200,'sha256':PARENT_SHA}
    pool = load_manifest(POOL)
    fixed = previous.manifest(previous.old.DEV)
    archive = read_json(PILOT/'new/generation.json')['rows']
    assert [r['id'] for r in archive] == [f'{i:04}' for i in range(1,10)] + ['new-1','new-2'] + [f'probe-{i}' for i in range(1,5)]
    assert len(fixed) == 9 and all(a['text']==b['text'] for a,b in zip(archive[:9],fixed,strict=True))
    rows = [{k:r[k] for k in ('id','kind','scene','text')} for r in archive]
    for r, words in zip(rows[11:], [('北京','上海'),('上海','北京'),('门','灯'),('灯','门')],strict=True):
        r['swap']=words
    rows += read_json(probes)['covered']
    assert len(rows)==19 and len({r['id'] for r in rows})==19
    synthetic = [previous.old.characters(r) for r in rows[9:]]
    old_rows = load_manifest(PILOT/'selection-final.jsonl')
    old_cache = {r['segment_id']:(r,tokens,x) for r,(tokens,x) in zip(old_rows,cfg['rows'],strict=True)}
    assert len(pool)==1536 and len(old_cache)==160
    excluded_sources={r['source'] for r in fixed} | {'2026年07月12日14点场','2026年07月31日21点场'}
    selected=[]; records=[]; near_synthetic=0; incompatible=0; reused=0
    assert len({r['segment_id'] for r in pool})==len({r['pcm_sha256'] for r in pool})==len(pool)
    for r in pool:
        assert r['source'] not in excluded_sources and '封存' not in r['source']+r['audio']
        assert previous.old.chinese(r) and r['music_evidence']=='machine_not_detected'
        assert not any(previous.old.duplicates(r,d) for d in fixed)
        chars = previous.old.characters(r)
        if any(SequenceMatcher(None,chars,t,autojunk=False).ratio()>=.85 for t in synthetic):
            near_synthetic+=1
            continue
        selected.append(r)
    hub=previous.load_hub()
    try:
        for i,r in enumerate(selected,1):
            clip_id=r['segment_id']; text=r['text']
            if clip_id in old_cache:
                recorded,tokens,x=old_cache[clip_id]
                assert recorded == r and old_vocab.encode(text)==tokens.tolist()
                reused+=1
            else:
                x=previous.encode(hub,r).half()
            size=len(previous.TextVocabulary.build([text]).encode(text))
            if not (1 <= size <= len(x) < previous.CAP):
                incompatible+=1
                continue
            assert x.shape[1]==768 and torch.isfinite(x).all()
            records.append((r,x))
            if i%128==0: print('prepared',i,flush=True)
    finally:
        hub.close()
    assert reused==160 and len(records)>160
    built=previous.TextVocabulary.build(r['text'] for r,_ in records)
    vocab=previous.TextVocabulary(old_vocab.tokens+sorted(set(built.tokens)-set(old_vocab.tokens)))
    data=[(torch.tensor(vocab.encode(r['text'])),x) for r,x in records]
    assert all(previous.UNK_ID not in keys for keys,_ in data)
    output=work/'targets.pt'; assert not output.exists()
    files=work/'training-private.jsonl'
    with files.open('x') as stream:
        stream.writelines(json.dumps(r,ensure_ascii=False)+'\n' for r,_ in records)
    previous.tp.atomic_torch_save(output,{'rows':data,'vocab':vocab.tokens,'center':cfg['center'],
                                             'scale':cfg['scale'],'contract':cfg['contract']})
    write_json(work/'eval-private.json',rows)
    cfg_hash=c.file_sha256(output)
    audit={'clips':len(records),'sources':len({r['source'] for r,_ in records}),
           'seconds':sum(r['duration_s'] for r,_ in records),'frames':sum(len(x) for _,x in data),
           'pool_sha256':POOL_SHA,'training_sha256':c.file_sha256(files), 'cache_sha256':cfg_hash,
           'eval_sha256':c.file_sha256(work/'eval-private.json'),'parent_sha256':PARENT_SHA,
           'reused':reused,'near_synthetic':near_synthetic,'incompatible':incompatible,
           'old_vocab':len(old_vocab),'vocab':len(vocab),'dev_unknown_before':covered(old_vocab,rows[:9]),
           'dev_unknown_after':covered(vocab,rows[:9]),'evaluation_items':len(rows)}
    write_json(work/'prepared.json',audit)
    print(audit,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('work',type=Path)
    main(p.parse_args().work)
