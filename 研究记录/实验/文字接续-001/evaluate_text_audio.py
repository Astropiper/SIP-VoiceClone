"""Score the complete, untrimmed development WAVs in an isolated offline run."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

ROOT = Path('/data/wsl/语音信息合成')
PAIR = ROOT / '实验/整句续练对照-001'
sys.path.insert(0, str(PAIR))
import compare as c


def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert torch.version.cuda is None
    assert all(os.environ.get(k)=='1' for k in ('HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TRANSFORMERS_OFFLINE'))
    run = Path(sys.argv[1]).resolve(strict=True)
    out = Path(sys.argv[2]).resolve()
    out.mkdir(mode=0o700)
    generation = json.loads((run/'generation.json').read_bytes())
    rows = generation['rows']
    assert [r['id'] for r in rows] == [f'{i:04}' for i in range(1,10)]+['new-1','new-2']
    repo = c.find_repo(ROOT,None)
    speaker, templates = c.load_speaker(repo,ROOT/'模型/campplus',repo/'说话声纹.json')
    asr = c.VerifiedASR(repo=repo, model_dir=ROOT/'模型/ASR-project-verified-001',device='cpu',dtype='float32',
                       batch_size=2,max_new_tokens=256,language='Chinese')
    asr.load()
    results, private = [], []
    for row in rows:
        key = row['id']
        reference = c.normalize_text(row['text'])
        assert reference
        tracks = row['tracks']
        roles = list(tracks)
        assert roles == (['prediction','real_features'] if row['kind']=='dev' else ['prediction'])
        with tempfile.TemporaryDirectory(dir=out) as scratch:
            paths = []
            for role in roles:
                track = tracks[role]
                file = Path(track['path']).resolve(strict=True)
                assert file.parent == run/'audio' and hashlib.sha256(file.read_bytes()).hexdigest() == track['sha256']
                wav = c.read_mono(file,16000)
                assert wav.size>0 and np.isfinite(wav).all()
                assert abs(wav.size/16000-track['seconds'])<.0002
                a = str(Path(scratch)/f'{role}.wav')
                sf.write(a,c.loudness_match(wav),16000,subtype='PCM_16')
                paths.append(a)
            transcripts = asr.transcribe(paths)
            embeddings = speaker.embed(paths)
            assert len(transcripts)==len(embeddings)==len(roles)
            metrics = {}
            for role, tr, embed in zip(roles,transcripts,embeddings,strict=True):
                assert tr['error'] is None and tr['text'] is not None
                cosine = float(np.clip(templates@embed,-1.,1.).max())
                assert math.isfinite(cosine)
                counts = c.edit_counts(reference,c.normalize_text(tr['text']))
                metrics[role] = {**{k:v for k,v in tracks[role].items() if k not in ('path','sha256')},
                                 **counts,'speaker_cosine':cosine}
        results.append({'case':key,'kind':row['kind'],'scene':row['source_key'],'characters':len(reference),'tracks':metrics})
        private.append({'case':key,'reference':row['text'],'asr':dict(zip(roles,transcripts,strict=True))})
        print(f'SCORED {key}',flush=True)
    groups = {}
    for kind,role in [('dev','prediction'),('dev','real_features'),('new','prediction')]:
        items=[r for r in results if r['kind']==kind]
        chars=sum(r['characters'] for r in items)
        scores=[r['tracks'][role] for r in items]
        groups[f'{kind}_{role}']={'clips':len(items),'chars':chars,'edits':sum(r['edit_distance'] for r in scores),
           'median_speaker':statistics.median(r['speaker_cosine'] for r in scores),
           'median_seconds':statistics.median(r['seconds'] for r in scores),
           'hit_limit':sum(r.get('hit_limit',False) for r in scores)}
    c.exclusive_write_json(out/'private-transcripts.json',private)
    c.exclusive_write_json(out/'summary.json',{'status':'completed','checkpoint_sha256':generation['checkpoint_sha256'],
                           'groups':groups,'cases':results})
    print(json.dumps(groups),flush=True)


if __name__ == '__main__':
    main()
