"""Full-length only-text evaluation for independent aligned generation models."""
import inspect
import json
from pathlib import Path
import sys

ROOT = Path('/data/wsl/语音信息合成')
sys.path.insert(0, str(ROOT / '实验/第二步文字接续-PoBen5'))
import run_text as r
import compare as c
import torch

NOISE_SEED = 22201
FLOW_STEPS = 32
NEW = ('今天我们先说第一件事。', '如果明天下雨，我们就改天再见。')


def character_text(text):
    return r.old.characters({'text': text})


def encode_text(text, vocabulary):
    chars = character_text(text)
    tokens = r.TextVocabulary(vocabulary).encode(chars)
    if len(tokens) != len(chars):
        raise ValueError('One phonetic token per character is required')
    return tokens


@torch.inference_mode()
def evaluate(model, cfg, arm, output, step, train_examples=0):
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    (output / 'audio').mkdir()
    (output / 'score-input').mkdir()
    dev = r.manifest(r.old.DEV)
    scenes = {source: str(i + 1) for i, source in enumerate(sorted({row['source'] for row in dev}))}
    cases = [{'id': f'{i + 1:04d}', 'kind': 'dev', 'scene': scenes[row['source']], 'text': row['text'], 'source_row': row}
             for i, row in enumerate(dev)]
    cases.extend({'id': f'new-{i + 1}', 'kind': 'new', 'scene': 'new', 'text': text} for i, text in enumerate(NEW))
    pairs = json.loads((ROOT / '实验/旧二换词-SeQPdc/protocol.json').read_bytes())['pairs']
    for i, pair in enumerate(pairs):
        for branch, text, words in zip(('A', 'B'), pair['prompts'], (pair['words'], pair['words'][::-1]), strict=True):
            cases.append({'id': f'swap-{i + 1}-{branch}', 'kind': 'swap', 'scene': pair['scene'], 'text': text, 'words': words})
    for i, row in enumerate(cfg['rows'][:train_examples]):
        # Training text stays private and is supplied by preparation metadata.
        if 'text' not in row:
            continue
        cases.append({'id': f'train-{i + 1}', 'kind': 'train', 'scene': 'train', 'text': row['text']})
    decoder, voc = r.load_voc_and_decoder()
    model.eval()
    tracks = []
    hub = None
    try:
        for case in cases:
            ids = encode_text(case['text'], cfg['vocab'])
            tokens = torch.tensor([ids])
            features, lengths, hit, durations, borrowed = model.generate(tokens, torch.tensor([len(ids)]), arm,
                                                                        seed=NOISE_SEED, steps=FLOW_STEPS, cap=r.CAP)
            frames = int(lengths.item())
            r.require(not borrowed and features.shape == (1, frames, 768) and bool(features.isfinite().all()), 'Invalid only-text output')
            meta = r.render(decoder, voc, features, frames, output / 'audio' / f'{case["id"]}-prediction.wav')
            item = {k: v for k, v in case.items() if k != 'source_row'}
            item.update({'unknown': sum(token == r.UNK_ID for token in ids), 'hit_limit': bool(hit.item()),
                         'predicted_durations': durations[0].tolist(), 'audio': meta})
            tracks.append(item)
            if case['kind'] == 'dev':
                if hub is None:
                    hub = r.load_hub()
                true = r.encode(hub, case['source_row'], development=True).unsqueeze(0)
                control = r.render(decoder, voc, true, true.shape[1], output / 'audio' / f'{case["id"]}-real.wav')
                tracks.append({'id': case['id'] + '-real', 'kind': 'control', 'scene': case['scene'], 'text': case['text'], 'audio': control})
        del decoder, voc
    finally:
        if hub is not None:
            hub.close()
    asr = c.VerifiedASR(repo=c.find_repo(ROOT, None), model_dir=ROOT / '模型/ASR-project-verified-001',
                        device='cpu', dtype='float32', batch_size=2, max_new_tokens=256, language='Chinese')
    asr.load()
    private = []
    for start in range(0, len(tracks), 2):
        batch = tracks[start:start + 2]
        paths = []
        for row in batch:
            wav = c.read_mono(row['audio']['path'], 16000)
            path = output / 'score-input' / f'{row["id"]}.wav'
            r.sf.write(path, c.loudness_match(wav), 16000, subtype='PCM_16')
            paths.append(path)
        results = asr.transcribe(paths)
        for row, result in zip(batch, results, strict=True):
            r.require(result['error'] is None and isinstance(result['text'], str), 'ASR failed')
            normalized = c.normalize_text(result['text'])
            row['score'] = c.edit_counts(c.normalize_text(row['text']), normalized)
            if row['kind'] == 'swap':
                wanted, other = map(c.normalize_text, row['words'])
                row['score'].update({'target_present': wanted in normalized, 'other_present': other in normalized,
                                     'target_only': wanted in normalized and other not in normalized})
            private.append({'id': row['id'], 'transcript': result})
    aggregates = {}
    for kind in ('dev', 'new', 'control', 'train'):
        selected = [row for row in tracks if row['kind'] == kind]
        aggregates[kind] = {'edits': sum(row['score']['edit_distance'] for row in selected),
                            'chars': sum(len(c.normalize_text(row['text'])) for row in selected),
                            'unknown': sum(row.get('unknown', 0) for row in selected),
                            'hit_limit': sum(row.get('hit_limit', False) for row in selected)}
    aggregates['by_scene'] = {scene: sum(row['score']['edit_distance'] for row in tracks if row['kind'] == 'dev' and row['scene'] == scene)
                              for scene in scenes.values()}
    swaps = {row['id']: row['score']['target_only'] for row in tracks if row['kind'] == 'swap'}
    aggregates['swap_pairs'] = {str(i): swaps[f'swap-{i}-A'] and swaps[f'swap-{i}-B'] for i in range(1, 5)}
    r.tp.atomic_json(output / 'transcripts-private.json', private)
    r.tp.atomic_json(output / 'scores-private.json', {'step': step, 'arm': arm, 'seed': NOISE_SEED, 'flow_steps': FLOW_STEPS, 'rows': tracks})
    r.tp.atomic_json(output / 'summary.json', {'status': 'completed', 'step': step, 'arm': arm, 'seed': NOISE_SEED,
                                             'scope': 'only-text predictions; real-feature control separate', 'aggregates': aggregates,
                                             'rows': [{k: v for k, v in row.items() if k != 'text'} for row in tracks]})
    print(json.dumps({'SCORED': arm, 'step': step, 'aggregates': aggregates}), flush=True)
    return aggregates
