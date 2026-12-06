#!/usr/bin/env python3
"""Repair aligned.pt vocab prefix '<pad>','<unk>' -> aligned-v2.pt using CPU-only python."""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch

SRC = Path('/data/wsl/语音信息合成/实验/按字对齐-T22-7f3aC9/aligned.pt')
OUT_DIR = Path('/data/wsl/语音信息合成/实验/按字对齐-T22-7f3aC9-repair')

CONTRACT = {
    'encoder_id': 'hubert:TencentGameMate/chinese-hubert-base@fce0375452b1dd6c080ac3248d423d4d037bc831:sha256:2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8',
    'feature_id': 'hubert:TencentGameMate/chinese-hubert-base@fce0375452b1dd6c080ac3248d423d4d037bc831:sha256:2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8:layer-12:dim-768',
    'layer': 12, 'dim': 768, 'sample_rate': 16000, 'receptive_field': 400, 'stride': 320,
    'first_frame_seconds': 199.5/16000, 'frame_step_seconds': 0.02,
    'decoder_sha256': 'e11ea519843d6339072b03046011fd57e8d7f77c7f62c9c081d0a01940beabed',
}
EXPECTED_SRC_SHA = 'ed218e0afbca7d4557195417356a98629b0d72efaff1721b9398739d05eede70'
# Existing pypinyin 0.55.0 package from the already-installed venv-cu121; no install/download.
PYPINYIN_SITE = '/data/wsl/语音信息合成/程序/SIP-VoiceClone/venv-cu121/lib/python3.12/site-packages'


def require(c, m):
    if not c: raise RuntimeError(m)


def sha256_file(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda: f.read(65536), b''): h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    require(root.is_dir(), 'root_bad')
    require(out.is_relative_to(root/'实验'), 'out_path')
    require(not out.exists(), 'out_exists')
    out.mkdir(mode=0o700, parents=True)
    os.umask(0o077)
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    os.environ['HOME'] = str(out)
    os.environ['TMPDIR'] = str(out/'tmp')
    os.environ['XDG_CACHE_HOME'] = str(out/'cache')
    for dd in (out/'tmp', out/'cache'): dd.mkdir(mode=0o700)

    log_path = out/'repair.log'
    def log(msg):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
        print(line, flush=True)
        with log_path.open('a') as f: f.write(line+'\n')

    start = time.monotonic()
    try:
        log(f'python torch.version.cuda={torch.version.cuda}')
        require(torch.version.cuda is None, 'NOT_CPU_ONLY')

        require(SRC.exists() and sha256_file(SRC) == EXPECTED_SRC_SHA, 'src_sha')
        log(f'src sha verified: {EXPECTED_SRC_SHA}')

        d = torch.load(SRC, weights_only=False, map_location='cpu')
        vocab = d['vocab']
        log(f'vocab prefix={vocab[:6]} len={len(vocab)}')
        require(vocab[:2] == ['<pad>', ' '], 'vocab_prefix_not_space')
        require(vocab[2:] == sorted(vocab[2:]), 'pinyin_not_sorted')
        require('<unk>' not in vocab, 'unk_already_present')

        # Corrected vocab: index 1 becomes <unk>, all pinyin token IDs unchanged.
        new_vocab = ['<pad>', '<unk>'] + vocab[2:]
        require(len(new_vocab) == len(vocab), 'vocab_len_changed')
        mapping = {t: i for i, t in enumerate(new_vocab)}
        require(mapping['<unk>'] == 1, 'unk_wrong_id')

        # Verify no token id 0/1 used, and lengths are consistent.
        bad_tokens = 0
        for r in d['rows']:
            ids = r['tokens'].tolist()
            if any(i < 2 for i in ids): bad_tokens += 1
            if len(ids) != r['durations'].numel(): bad_tokens += 1
        require(bad_tokens == 0, f'bad_token_rows:{bad_tokens}')
        log(f'token check ok, rows={len(d["rows"])} all_ids>=2')

        # Re-encode with TextVocabulary semantics using existing pypinyin 0.55.0.
        sys.path.insert(0, '/data/wsl/语音信息合成/程序/SIP-VoiceClone')
        sys.path.insert(0, PYPINYIN_SITE)
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        import pypinyin
        log(f'pypinyin={pypinyin.__version__}')
        require(pypinyin.__version__ == '0.55.0', 'pypinyin_version')
        from tts.text import TextVocabulary
        tv = TextVocabulary(new_vocab)
        mismatches = []
        for i, r in enumerate(d['rows']):
            expected = tv.encode(r['text'])
            actual = r['tokens'].tolist()
            if expected != actual: mismatches.append(i)
        require(not mismatches, f'text_reencode_mismatch:{mismatches[:10]}')
        log('TextVocabulary.encode(text) matches all row tokens')

        # Verify contract and report any non-contract keys rather than fabricating pins.
        require(d['contract'] == CONTRACT, 'contract_mismatch')
        log(f'original_keys={list(d.keys())} source_hashes={len(d.get("source_hashes",{}))}')

        # Preserve provenance keys required by parent interface.
        v2 = out/'aligned-v2.pt'
        torch.save({
            'rows': d['rows'],
            'vocab': new_vocab,
            'center': d['center'],
            'scale': d['scale'],
            'contract': d['contract'],
            'training_source_sha256': d.get('training_source_sha256'),
            'source_hashes': d.get('source_hashes'),
        }, v2)
        sha = sha256_file(v2)
        log(f'saved {v2} bytes={v2.stat().st_size} sha={sha}')

        elapsed = time.monotonic()-start
        summary = {'status':'success','actual_seconds':elapsed,
                   'rows':len(d['rows']),'vocab_size':len(new_vocab),
                   'vocab_prefix':new_vocab[:4],
                   'provenance_keys':['training_source_sha256','source_hashes'],
                   'provenance_verified': all(k in d for k in ('training_source_sha256','source_hashes')),
                   'center_shape':list(d['center'].shape),'center_dtype':str(d['center'].dtype),
                   'scale_shape':list(d['scale'].shape),'scale_dtype':str(d['scale'].dtype),
                   'scale_min':float(d['scale'].min()),'scale_max':float(d['scale'].max()),
                   'contract':d['contract'],
                   'original_extra_keys':[k for k in d.keys() if k not in ('rows','vocab','center','scale','contract')]}
        (out/'exit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
        (out/'receipt.json').write_text(json.dumps(summary|{'out':str(out)},ensure_ascii=False,indent=2))
        log('SUMMARY '+json.dumps(summary,ensure_ascii=False))
    except Exception as e:
        elapsed = time.monotonic()-start
        err = {'status':'failed','actual_seconds':elapsed,'error':str(e)[:500]}
        log('FAILED '+str(e)); log(traceback.format_exc())
        (out/'exit.json').write_text(json.dumps(err,ensure_ascii=False,indent=2))
        (out/'receipt.json').write_text(json.dumps(err|{'out':str(out)},ensure_ascii=False,indent=2))
        raise
    log('done')


if __name__=='__main__': main()