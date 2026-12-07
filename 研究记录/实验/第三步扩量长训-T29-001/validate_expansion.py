#!/usr/bin/env python3
"""Independently recheck the expanded manifest against frozen splits."""
import argparse
import hashlib
import json
from pathlib import Path
import soundfile as sf

SR = 16000


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pcm_key(samples):
    return hashlib.sha256(str(SR).encode() + b'\0' + samples.astype('<i2').tobytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment-root', type=Path, required=True)
    parser.add_argument('--expanded', type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment_root
    train = rows(root / 'split/train.jsonl')
    valid = rows(root / 'split/valid.jsonl')
    test = rows(root / 'split/test.jsonl')
    audit = json.loads((root / 'split/audit.json').read_text())
    protected = set(audit['protected_sources'])
    train_sources = {row['source'] for row in train}
    known = {row['pcm_sha256'] for row in train + valid + test}
    extra = rows(args.expanded / 'extra-train.jsonl')
    merged = rows(args.expanded / 'train-expanded.jsonl')
    errors = []
    seen = set()
    total_seconds = 0.0
    for row in extra:
        if row['source'] not in train_sources or row['source'] in protected:
            errors.append('protected source ' + row['source'])
        path = Path(row['audio'])
        if not path.is_file():
            errors.append('missing ' + str(path))
            continue
        if sha_file(path) != row['sha256']:
            errors.append('file digest ' + str(path))
        with sf.SoundFile(str(path)) as handle:
            if (handle.samplerate, handle.channels, handle.subtype) != (SR, 1, 'PCM_16'):
                errors.append('format ' + str(path))
            samples = handle.read(dtype='int16')
        key = pcm_key(samples)
        if key != row['pcm_sha256']:
            errors.append('pcm digest ' + str(path))
        if key in known or key in seen:
            errors.append('duplicate pcm ' + str(path))
        seen.add(key)
        if abs(len(samples) / SR - row['duration_s']) > 0.01:
            errors.append('duration ' + str(path))
        total_seconds += len(samples) / SR
    if len(merged) != len(train) + len(extra):
        errors.append('merged row count')
    result = {
        'extra_clips': len(extra), 'expanded_clips': len(merged), 'train_clips': len(train),
        'extra_hours': round(total_seconds / 3600, 4),
        'expanded_hours': round((total_seconds + sum(r['duration_s'] for r in train)) / 3600, 4),
        'sources_in_extra': len({r['source'] for r in extra}),
        'source_intersection_valid_test': len({r['source'] for r in extra} & {r['source'] for r in valid + test}),
        'protected_intersection': len({r['source'] for r in extra} & protected),
        'pcm_intersection_existing': len({r['pcm_sha256'] for r in extra} & known),
        'errors': errors[:20], 'error_count': len(errors),
        'validator': 'independent decoded PCM and file digest recheck',
    }
    (args.expanded / 'validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
