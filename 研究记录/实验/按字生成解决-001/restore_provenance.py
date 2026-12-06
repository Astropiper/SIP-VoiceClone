#!/usr/bin/env python3
"""Restore provenance keys into aligned-v2.pt without changing rows/vocab/center/scale/contract."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

ORIG = Path('/data/wsl/语音信息合成/实验/按字对齐-T22-7f3aC9/aligned.pt')
V2 = Path('/data/wsl/语音信息合成/实验/按字对齐-T22-7f3aC9-repair/aligned-v2.pt')
ORIG_SHA = 'ed218e0afbca7d4557195417356a98629b0d72efaff1721b9398739d05eede70'
V2_SHA = 'd6f42bbe3a815ae8b7ca6ae757a298c3a4506d3046b611f8687e7d99d6729a78'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda: f.read(65536), b''):
            h.update(c)
    return h.hexdigest()


def require(c, m):
    if not c:
        raise RuntimeError(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    require(root.is_dir(), 'root_bad')
    require(out.is_relative_to(root / '实验'), 'out_path')
    require(not out.exists(), 'out_exists')
    out.mkdir(mode=0o700, parents=True)
    os.umask(0o077)
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    os.environ['HOME'] = str(out)
    os.environ['TMPDIR'] = str(out/'tmp')
    os.environ['XDG_CACHE_HOME'] = str(out/'cache')
    (out/'tmp').mkdir(mode=0o700)

    log_path = out/'restore-provenance.log'
    def log(msg):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
        print(line, flush=True)
        with log_path.open('a') as f:
            f.write(line + '\n')

    try:
        log(f'torch.version.cuda={torch.version.cuda}')
        require(torch.version.cuda is None, 'not_cpu_only')
        require(sha(ORIG) == ORIG_SHA, 'orig_sha')
        require(sha(V2) == V2_SHA, 'v2_sha')
        o = torch.load(ORIG, weights_only=False, map_location='cpu')
        v = torch.load(V2, weights_only=False, map_location='cpu')
        require(v['vocab'][:2] == ['<pad>', '<unk>'], 'bad_vocab')
        require(v['contract'] == o['contract'], 'contract_mismatch')
        for k in ('training_source_sha256', 'source_hashes'):
            require(k in o, 'orig_missing_'+k)
        log(f'original provenance training_source_sha256={o["training_source_sha256"]} source_hashes={len(o["source_hashes"])}')

        result = out/'aligned-v2-provenance.pt'
        torch.save({
            'rows': v['rows'], 'vocab': v['vocab'], 'center': v['center'],
            'scale': v['scale'], 'contract': v['contract'],
            'training_source_sha256': o['training_source_sha256'],
            'source_hashes': o['source_hashes'],
        }, result)
        digest = sha(result)
        log(f'saved {result} sha={digest}')
        summary = {'status':'success','sha256':digest,'rows':len(v['rows']),
                   'vocab_prefix':v['vocab'][:4],
                   'training_source_sha256':o['training_source_sha256'],
                   'source_hashes_count':len(o['source_hashes']),
                   'keys':['rows','vocab','center','scale','contract','training_source_sha256','source_hashes']}
        (out/'exit.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        (out/'receipt.json').write_text(json.dumps(summary|{'out':str(out)}, ensure_ascii=False, indent=2))
        log('SUMMARY '+json.dumps(summary, ensure_ascii=False))
    except Exception as e:
        err = {'status':'failed','error':str(e)[:500]}
        log('FAILED '+str(e))
        (out/'exit.json').write_text(json.dumps(err, ensure_ascii=False, indent=2))
        (out/'receipt.json').write_text(json.dumps(err|{'out':str(out)}, ensure_ascii=False, indent=2))
        raise
    log('done')


if __name__=='__main__':
    main()