"""Count word/pronunciation coverage in the frozen training manifests; no inference."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.root != Path('/data/wsl/语音信息合成'):
        raise ValueError('Pinned private helper root is required')
    os.umask(0o077)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    sys.path.insert(0, str(args.root / '实验/第二步文字接续-PoBen5'))
    import run_text as r
    exp = args.root / '实验'
    files = [exp / '第二步文字接续-PoBen5/develop-001/selected.jsonl',
             exp / '旧二扩量-14MK2H/selected.jsonl']
    ck = exp / '旧二扩量-14MK2H/snapshots/text-38400.pt'
    r.require(r.tp.sha256_file(ck) == '6e28569ccebe38bec07dcf19c82aa938bb904f9e252b933038cdef68659e45dd', 'Checkpoint changed')
    _, vocab = r.reload(ck)
    plans = json.loads((exp / '旧二换词-SeQPdc/protocol.json').read_bytes())['pairs']
    result = []
    for path in files:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        tokens = Counter(token for row in rows for token in vocab.encode(row['text']))
        pairs = []
        for plan in plans:
            words = []
            for word in plan['words']:
                ids = vocab.encode(word)
                counts = [row['text'].count(word) for row in rows]
                sequences = []
                for row in rows:
                    encoded = vocab.encode(row['text'])
                    sequences.append(sum(encoded[j:j + len(ids)] == ids for j in range(len(encoded) - len(ids) + 1)))
                words.append({'word': word, 'word_occurrences': sum(counts),
                              'word_recordings': sum(count > 0 for count in counts),
                              'pronunciation_sequence_occurrences': sum(sequences),
                              'individual_token_occurrences': [tokens[token] for token in ids],
                              'unknown_tokens': sum(token == r.UNK_ID for token in ids)})
            pairs.append({'id': plan['id'], 'words': words})
        result.append({'manifest': str(path), 'sha256': r.tp.sha256_file(path),
                       'recordings': len(rows), 'pairs': pairs})
    r.tp.atomic_json(args.out / 'coverage.json', {'status': 'completed', 'manifests': result,
                                                'labels': 'original machine transcripts; word frequency is not alignment quality',
                                                'checkpoint_updates': 0})
    r.tp.atomic_json(args.out / 'exit.json', {'status': 'completed', 'checkpoint_updates': 0})
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
