#!/usr/bin/env python3
"""Prepare aligned training data for first 512 eligible rows using existing MFA."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import time
import traceback
import unicodedata
from pathlib import Path

import soundfile as sf
import sys
import torch
# CPU-only python and existing pypinyin 0.55.0 are enforced below.
if torch.version.cuda is not None:
    raise RuntimeError('prepare_alignment requires CPU-only python')
sys.path.insert(0, '/data/wsl/语音信息合成/程序/SIP-VoiceClone/venv-cu121/lib/python3.12/site-packages')
import pypinyin
if pypinyin.__version__ != '0.55.0':
    raise RuntimeError('unexpected pypinyin version: ' + pypinyin.__version__)

MFA_BIN = Path('/data/wsl/语音信息合成/实验/细标时对照-TnFFoA/mfa-tools/env/bin/mfa')
MFA_DICT = Path('/data/wsl/语音信息合成/实验/细标时对照-TnFFoA/mfa-assets/mandarin_china_mfa.dict')
MFA_MODEL_ZIP = Path('/data/wsl/语音信息合成/实验/细标时对照-TnFFoA/mfa-assets/mandarin_mfa.zip')
CACHE_TARGETS = Path('/data/wsl/语音信息合成/实验/字音扩量-task21-ncZLmW/targets.pt')
CACHE_MANIFEST = Path('/data/wsl/语音信息合成/实验/字音扩量-task21-ncZLmW/training-private.jsonl')
AUDIO_POOL = Path('/data/wsl/语音信息合成/实验/全库训练数据-001/train-A-all')
DEV_CASES = Path('/data/wsl/语音信息合成/实验/整句续练对照-001/cases.jsonl')
SEALED_ITEMS = Path('/data/wsl/语音信息合成/实验/还原封存测评-001/items.json')
EXCLUDED_DATES = {'2026年07月12日14点场', '2026年07月31日21点场'}

CONTRACT = {
    'encoder_id': 'hubert:TencentGameMate/chinese-hubert-base@fce0375452b1dd6c080ac3248d423d4d037bc831:sha256:2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8',
    'feature_id': 'hubert:TencentGameMate/chinese-hubert-base@fce0375452b1dd6c080ac3248d423d4d037bc831:sha256:2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8:layer-12:dim-768',
    'layer': 12, 'dim': 768, 'sample_rate': 16000, 'receptive_field': 400, 'stride': 320,
    'first_frame_seconds': 199.5/16000, 'frame_step_seconds': 0.02,
    'decoder_sha256': 'e11ea519843d6339072b03046011fd57e8d7f77c7f62c9c081d0a01940beabed',
}
FIRST_FRAME = CONTRACT['first_frame_seconds']
FRAME_STEP = CONTRACT['frame_step_seconds']
EXPECTED = {
    'targets': '768589e5bade621810fba5dc20eed7de576ba9cf1ecfd75ecc03efac7148df57',
    'manifest': '9401e441e3f12f53169103a40725ca41b71f8316e3b0dc91075c2f80b8f759fc',
    'dict': '0881d4e338e26509d022992cb5b897ead24a176448f534481238cb3a7fe949f0',
    'model': 'c4c91c499ada0de35346481d4af69c7328075ddb0ce16a8cfb19fc74d0401199',
    'mfa_bin': '4898b98fdcb88488569ed93e2839d37bfe7d25637e4656134ab260a6acd12d85',
}
TARGET = 512
MIN_OK = 400


def require(c, msg):
    if not c: raise RuntimeError(msg)


def sha256_file(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''): h.update(chunk)
    return h.hexdigest()


def load_manifest(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def characters(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text) if unicodedata.category(c)[0] in 'LN')


def all_cjk(chars):
    return all(unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in chars)


def chinese_check(row):
    chars = characters(row['text'])
    return (sum(unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in chars) >= 6
            and all(c.isdecimal() or unicodedata.name(c, '').startswith('CJK UNIFIED IDEOGRAPH') for c in chars))


def verify_audio(row, audio_dir):
    p = Path(row['audio']).resolve()
    require(p.parent == audio_dir.resolve() and p.suffix == '.flac', 'audio_outside_pool')
    require(sha256_file(p) == row['sha256'], 'audio_sha')
    with sf.SoundFile(p) as f:
        require((f.samplerate, f.channels, f.subtype) == (16000, 1, 'PCM_16'), 'audio_fmt')
        require(abs(len(f)/16000 - row['duration_s']) < .002, 'audio_dur')
        pcm = f.read(dtype='int16').astype('<i2', copy=False).tobytes()
    require(hashlib.sha256(b'16000\0'+pcm).hexdigest() == row['pcm_sha256'], 'audio_pcm_sha')


def bound_frame(t, n):
    return max(0, min(n, math.ceil((t - FIRST_FRAME)/FRAME_STEP)))


def to_pinyin(chars):
    from pypinyin import Style, lazy_pinyin
    return lazy_pinyin(chars, style=Style.TONE3, neutral_tone_with_five=True, tone_sandhi=True)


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
    os.environ['MFA_ROOT_DIR'] = str(out/'mfa-state')
    os.environ['XDG_CACHE_HOME'] = str(out/'cache')
    for d in (out/'tmp', out/'mfa-state', out/'cache'): d.mkdir(mode=0o700)

    log_path = out/'prepare.log'
    def log(msg):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
        print(line, flush=True)
        with log_path.open('a') as f: f.write(line+'\n')

    start = time.monotonic()
    try:
        log(f'start out={out}')
        require(sha256_file(CACHE_TARGETS) == EXPECTED['targets'], 'targets_sha')
        require(sha256_file(CACHE_MANIFEST) == EXPECTED['manifest'], 'manifest_sha')
        for p, k in ((MFA_DICT,'dict'),(MFA_MODEL_ZIP,'model'),(MFA_BIN,'mfa_bin')):
            require(p.exists() and sha256_file(p) == EXPECTED[k], 'asset_sha:'+p.name)
        cache = torch.load(CACHE_TARGETS, weights_only=True)
        rows_cache = cache['rows']
        require(cache['contract'] == CONTRACT, 'contract')
        log(f'cache rows={len(rows_cache)} vocab={len(cache["vocab"])}')
        mfa_chars = {ln.split()[0] for ln in MFA_DICT.read_text().splitlines() if ln.strip()}
        log(f'dict_chars={len(mfa_chars)}')

        excluded = set(EXCLUDED_DATES)
        for p in (DEV_CASES, SEALED_ITEMS):
            if not p.exists(): continue
            if p.suffix == '.jsonl':
                excluded |= {json.loads(x)['source'] for x in p.read_text().splitlines() if x.strip()}
            else:
                excluded |= {it.get('source','') for it in json.loads(p.read_text())}
        excluded.discard('')
        log(f'excluded={len(excluded)}')

        manifest = load_manifest(CACHE_MANIFEST)
        require(len(manifest) == len(rows_cache), 'manifest_len')

        accepted_idx, rej_elig = [], {}
        for i, row in enumerate(manifest):
            if len(accepted_idx) >= TARGET: break
            reason = None
            if row['source'] in excluded or '封存' in (row['source']+row['audio']):
                reason = 'excluded_source'
            elif not chinese_check(row): reason = 'not_chinese'
            else:
                chars = characters(row['text'])
                if not all_cjk(chars): reason = 'non_cjk'
                elif any(c not in mfa_chars for c in chars): reason = 'oov'
            if reason:
                rej_elig[reason] = rej_elig.get(reason,0)+1; continue
            try: verify_audio(row, AUDIO_POOL)
            except RuntimeError as e:
                rej_elig[str(e)] = rej_elig.get(str(e),0)+1; continue
            n = rows_cache[i][1].shape[0]
            with sf.SoundFile(row['audio']) as f: exp = 1+(len(f)-400)//320
            if n != exp: rej_elig['frame_mismatch'] = rej_elig.get('frame_mismatch',0)+1; continue
            accepted_idx.append(i)
        log(f'eligible={len(accepted_idx)} rej={rej_elig}')
        require(len(accepted_idx) >= TARGET, f'eligible_lt_{TARGET}')
        accepted_idx = accepted_idx[:TARGET]

        # corpus
        corpus = out/'corpus'; corpus.mkdir(mode=0o700)
        spk_of, utt = {}, {}
        for idx in accepted_idx:
            row = manifest[idx]; src = row['source']
            if src not in spk_of: spk_of[src] = f'S{len(spk_of):04d}'
            spk = spk_of[src]; sd = corpus/spk; sd.mkdir(mode=0o700, exist_ok=True)
            uid = row['segment_id']; dst = sd/f'{uid}.wav'
            with sf.SoundFile(row['audio']) as f: pcm = f.read(dtype='int16')
            sf.write(dst, pcm, 16000, subtype='PCM_16')
            with sf.SoundFile(dst) as f:
                require((f.samplerate,f.channels,f.subtype)==(16000,1,'PCM_16'), 'wav_fmt')
                require(abs(len(f)/16000-row['duration_s'])<.002, 'wav_dur')
            chars = characters(row['text']); (sd/f'{uid}.lab').write_text(' '.join(chars)+'\n')
            pinyin = to_pinyin(chars); require(len(pinyin)==len(chars), 'pinyin_len')
            utt[uid] = {'row':row,'spk':spk,'chars':chars,'pinyin':pinyin,'n':rows_cache[idx][1].shape[0],'idx':idx}
        log(f'corpus utt={len(utt)} speakers={len(spk_of)}')

        # MFA
        mfa_out = out/'mfa-output'; mfa_out.mkdir(mode=0o700)
        cfg = out/'mfa-config.yaml'
        cfg.write_text(f'language: unknown\ntemporary_directory: {out}/mfa-state\nuse_postgres: false\nclean: true\nnum_jobs: 2\n')
        env = os.environ.copy(); env['PATH'] = str(MFA_BIN.parent)+':'+env.get('PATH','')
        cmd = [str(MFA_BIN),'align',str(corpus),str(MFA_DICT),str(MFA_MODEL_ZIP),str(mfa_out),
               '--config_path',str(cfg),'--output_format','json','--clean']
        log('mfa cmd='+' '.join(cmd))
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=5400)
        log(f'mfa exit={p.returncode}')
        if p.returncode: log('mfa stderr: '+p.stderr[-2000:]); raise RuntimeError('mfa_failed')

        # parse
        rows_out, pinyin_types, rej_parse, detail = [], set(), {}, []
        for uid, info in utt.items():
            row, spk, chars, pinyin = info['row'],info['spk'],info['chars'],info['pinyin']
            n, idx = info['n'], info['idx']; mf = mfa_out/spk/f'{uid}.json'
            if not mf.exists(): rej_parse['missing'] = rej_parse.get('missing',0)+1; continue
            try: data = json.loads(mf.read_text())
            except: rej_parse['json'] = rej_parse.get('json',0)+1; continue
            tier = data.get('tiers',{}).get('words',{})
            if tier.get('type') != 'interval': rej_parse['no_words'] = rej_parse.get('no_words',0)+1; continue
            entries = [e for e in tier.get('entries',[]) if len(e)==3 and str(e[2]).strip() and str(e[2]) not in ('<eps>','sil','sp')]
            if len(entries)!=len(chars): rej_parse['count'] = rej_parse.get('count',0)+1; continue
            if [str(e[2]) for e in entries]!=list(chars): rej_parse['label'] = rej_parse.get('label',0)+1; continue
            spans = [(float(e[0]),float(e[1])) for e in entries]; dur = float(row['duration_s'])
            ok = all(math.isfinite(s) and math.isfinite(e) and 0<=s<e<=dur+.08 for s,e in spans)
            if not ok: rej_parse['bad_span'] = rej_parse.get('bad_span',0)+1; continue
            bounds = [0.0]
            for k in range(len(spans)-1):
                e0,s1 = spans[k][1],spans[k+1][0]
                if s1>e0: bounds.append((e0+s1)/2)
                elif s1==e0: bounds.append(e0)
                else: ok=False; break
            if not ok: rej_parse['overlap'] = rej_parse.get('overlap',0)+1; continue
            bounds.append(dur)
            fb = [bound_frame(t,n) for t in bounds]; fb[0]=0; fb[-1]=n
            durs = [fb[k+1]-fb[k] for k in range(len(fb)-1)]
            if any(d<=0 for d in durs): rej_parse['zero'] = rej_parse.get('zero',0)+1; continue
            pinyin_types.update(pinyin)
            feat = rows_cache[idx][1]; require(feat.shape==(n,768) and feat.dtype==torch.float16, 'feat')
            rows_out.append({'id':str(idx),'text':chars,'tokens':pinyin,'features':feat,
                             'durations':torch.tensor(durs,dtype=torch.long),'source':row['source']})
            detail.append({'id':str(idx),'row':row,'chars':chars,'pinyin':pinyin,'durs':durs,'n':n})
        log(f'aligned={len(rows_out)} rej={rej_parse}')
        require(len(rows_out)>=MIN_OK, f'aligned_lt_{MIN_OK}')

        vocab = ['<pad>','<unk>']+sorted(pinyin_types)
        for r in rows_out:
            ids = [vocab.index(t) for t in r['tokens']]
            require(len(ids)==r['durations'].numel(), 'punc_len')
            r['tokens'] = torch.tensor(ids,dtype=torch.long)
        log(f'vocab={len(vocab)} pinyin={len(pinyin_types)}')

        allf = torch.cat([r['features'].float() for r in rows_out],dim=0)
        center, scale = allf.mean(0), allf.std(0).clamp_min(1e-8)
        total_frames = int(allf.shape[0])
        aligned = out/'aligned.pt'
        torch.save({'rows':rows_out,'vocab':vocab,'center':center,'scale':scale,'contract':CONTRACT,
                    'training_source_sha256':EXPECTED['manifest'],
                    'source_hashes':{d['id']:d['row']['sha256'] for d in detail}}, aligned)
        log(f'aligned.pt bytes={aligned.stat().st_size}')

        with (out/'selected-private.jsonl').open('w') as f:
            for d in detail: f.write(json.dumps(d['row'],ensure_ascii=False)+'\n')
        ok_ids = {d['id'] for d in detail}
        (out/'rejection-private.json').write_text(json.dumps([
            {'index':i,'status':'accepted' if str(i) in ok_ids else 'rejected','source':r['source']}
            for i,r in enumerate(manifest)],ensure_ascii=False,indent=2))
        (out/'alignment-protocol.json').write_text(json.dumps({
            'mfa_binary_sha256':EXPECTED['mfa_bin'],'mfa_dict_sha256':EXPECTED['dict'],
            'mfa_model_sha256':EXPECTED['model'],'mfa_config':cfg.read_text(),
            'mfa_command':' '.join(cmd),'mfa_exit_code':p.returncode,'mfa_stderr_tail':p.stderr[-1000:],
            'corpus_utt':len(utt),'corpus_speakers':len(spk_of),'eligible_scanned':len(accepted_idx),
            'aligned':len(rows_out),'eligible_rejections':rej_elig,'parse_rejections':rej_parse,
            'tokenization':'pypinyin TONE3 neutral_tone_with_five tone_sandhi on r.old.characters (no punctuation)',
            'duration_mapping':'frame=clamp(ceil((t-first_frame)/frame_step),0,n); internal boundaries at neighbor midpoint; head/tail pinned; zero/overlap rejects',
            'center_scale':'recomputed float32 from accepted frames',
            'cache_sha256':EXPECTED['targets'],'manifest_sha256':EXPECTED['manifest'],
            'timestamp':time.strftime('%Y-%m-%dT%H:%M:%S')},ensure_ascii=False,indent=2))
        elapsed = time.monotonic()-start
        summary = {'status':'success','actual_seconds':elapsed,'accepted':len(rows_out),
                   'total_frames':total_frames,'vocab_size':len(vocab),'pinyin_types':len(pinyin_types)}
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