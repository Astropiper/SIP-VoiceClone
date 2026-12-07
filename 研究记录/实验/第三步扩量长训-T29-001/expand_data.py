#!/usr/bin/env python3
"""Cut and re-screen clean sub-segments from music-rejected exported clips.

Only source sessions already in the frozen training split are considered.
Every output sub-segment must pass the original per-frame rule again:
singing < 0.5 and music < 0.5 on every frame; at least 3 speech frames >= 0.4.
No rule is relaxed. Parent ASR text is not reused as sub-segment text.
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path('/data/wsl/语音信息合成')
HERE = Path(__file__).resolve().parent
PROJECT = ROOT / '程序/UCAS-Speech-Dataset'
CLEAN = 140          # 1.4 s of frames at 10 ms
CUT = 1600           # 100 ms at 16 kHz
SR = 16000

_ADAPTER = None


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def pcm_key(samples):
    return sha_bytes(str(SR).encode() + b'\0' + samples.astype('<i2').tobytes())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


class Config:
    def model_dir(self, _name='aed'):
        return PROJECT / 'models/FireRedVAD/AED'
    def device(self):
        return 'cpu'
    def get(self, _key, default):
        return default


def init_worker():
    global _ADAPTER
    sys.path.insert(0, str(PROJECT))
    from voicedata.adapters.aed import FireRedAedAdapter
    _ADAPTER = FireRedAedAdapter(Config())
    _ADAPTER.load()


def read_int16(path):
    with sf.SoundFile(str(path)) as handle:
        if (handle.samplerate, handle.channels, handle.subtype) != (SR, 1, 'PCM_16'):
            raise ValueError('source format mismatch')
        return handle.read(dtype='int16')


def longest_clean(probs):
    ok = (probs[:, 1] < .5) & (probs[:, 2] < .5)
    best = None
    start = None
    for index, flag in enumerate(list(ok) + [False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start >= CLEAN and (best is None or index - start > best[1] - best[0]):
                best = (start, index)
            start = None
    return best


def process(item):
    row, out = item
    try:
        wave = read_int16(row['audio'])
        probs = _ADAPTER.frame_probs(wave)
        if probs.ndim != 2 or probs.shape[1] != 3 or not np.isfinite(probs).all():
            return None
        clean = longest_clean(probs)
        if clean is None:
            return None
        start, stop = clean
        left = start * 160 + CUT
        right = min(len(wave), stop * 160 - CUT)
        if right - left < int(1.2 * SR):
            return None
        if right - left > 12 * SR:
            right = left + 12 * SR
        cut = wave[left:right].copy()
        check = _ADAPTER.frame_probs(cut)
        if check.ndim != 2 or check.shape[1] != 3 or not np.isfinite(check).all():
            return None
        if (check[:, 1] >= .5).any() or (check[:, 2] >= .5).any():
            return None
        if (check[:, 0] >= .4).sum() < 3:
            return None
        key = pcm_key(cut)
        target = out / 'extra-audio' / (key + '.flac')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            return None
        sf.write(str(target), cut.astype(np.float32) / 32768.0, SR, subtype='PCM_16', format='FLAC')
        digest = sha_bytes(target.read_bytes())
        return {
            'audio': str(target), 'text': None, 'source': row['source'],
            'segment_id': row.get('segment_id', ''), 'sha256': digest,
            'pcm_sha256': key, 'duration_s': round(len(cut) / SR, 4),
            'parent_sha256': row['sha256'], 'parent_start_s': row.get('start_s'),
            'parent_duration_s': row.get('duration_s'),
            'parent_frames': len(probs), 'clean_start_frame': start,
            'clean_stop_frame': stop, 'speech_frames': int((check[:, 0] >= .4).sum()),
            'music_evidence': 'machine_re_verified_subbsegment',
            'parent_text': row.get('text', ''),
        }
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    split = HERE / 'split'
    audit = json.loads((split / 'audit.json').read_text())
    protected = set(audit['protected_sources'])
    train = read_rows(split / 'train.jsonl')
    train_sources = {row['source'] for row in train}
    valid = read_rows(split / 'valid.jsonl')
    test = read_rows(split / 'test.jsonl')
    known_pcm = {row['pcm_sha256'] for row in train + valid + test}
    full = read_rows(ROOT / '实验/全库训练数据-001/train.jsonl')
    scores = {}
    for line in (ROOT / '实验/还原训练数据-机筛-002/scores.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        scores[record['item'][1]] = record['score']
    candidates = []
    for row in full:
        if row['source'] not in train_sources or row['source'] in protected:
            continue
        score = scores.get(row['sha256'])
        if score is None or score.get('status') != 'detected':
            continue
        clean = score.get('frames', 0) - max(score.get('music_frames', 0), score.get('singing_frames', 0))
        if clean >= CLEAN:
            candidates.append((clean, row))
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    if args.limit:
        candidates = candidates[:args.limit]
    print(json.dumps({'candidates': len(candidates), 'protected_sources': len(protected)}), flush=True)
    results = []
    if candidates:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
            for index, result in enumerate(pool.map(process, [(row, out) for _, row in candidates]), 1):
                if result is not None:
                    results.append(result)
                if index % 200 == 0:
                    print(json.dumps({'processed': index, 'pass': len(results),
                                      'elapsed_s': time.monotonic() - started}), flush=True)
                if time.time() >= args.deadline:
                    break
    kept = []
    for row in results:
        if row['pcm_sha256'] in known_pcm:
            Path(row['audio']).unlink(missing_ok=True)
            continue
        if row['source'] not in train_sources or row['source'] in protected:
            Path(row['audio']).unlink(missing_ok=True)
            continue
        known_pcm.add(row['pcm_sha256'])
        kept.append(row)
    public = [{key: value for key, value in row.items() if key not in ('parent_text', 'parent_sha256')} for row in kept]
    write_rows(out / 'extra-train.jsonl', public)
    write_rows(out / 'parent-audit.jsonl', kept)
    expanded = list(train) + public
    write_rows(out / 'train-expanded.jsonl', expanded)
    summary = {
        'status': 'completed' if time.time() < args.deadline else 'deadline_stopped',
        'candidates': len(candidates), 'passed_recheck': len(results), 'kept_unique': len(kept),
        'duplicate_or_protected_removed': len(results) - len(kept),
        'new_hours': round(sum(row['duration_s'] for row in kept) / 3600, 4),
        'base_clips': len(train), 'expanded_clips': len(expanded),
        'base_hours': round(sum(row['duration_s'] for row in train) / 3600, 4),
        'rules': {'music_singing_reject': 0.5, 'speech_frame': 0.4, 'clean_frames': CLEAN,
                  'edge_cut_ms': 100, 'min_s': 1.2, 'max_s': 12},
        'workers': args.workers, 'elapsed_s': round(time.monotonic() - started, 3),
        'train_sha256': sha_bytes((split / 'train.jsonl').read_bytes()),
        'expanded_sha256': sha_bytes((out / 'train-expanded.jsonl').read_bytes()),
    }
    write_json(out / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
