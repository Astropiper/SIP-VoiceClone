"""Pinned, text-only scoring and strict synthesis for the aligned direct model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path('/data/wsl/语音信息合成')
RUN = ROOT / '实验/新二续练-T23-001'
SOURCE = ROOT / '实验/按字生成-T22-001'
BASE = ROOT / '实验/按字对齐-T22-7f3aC9-provenance/aligned-v2-provenance.pt'
sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'
sys.path.insert(0, str(SOURCE))
from score_compare import c, r, encode_text
from condition_model import Config, Model
import numpy as np
import torch

COUNTS = {'development': (24, 12, 8), 'final': (30, 12, 8)}
BREAKS = re.compile(r'[。！？!?；;]+')
CLAUSES = re.compile(r'[，、,：:]+')


def string_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def norm(text):
    return c.normalize_text(text)


def split_sentences(text):
    return [part.strip() for part in BREAKS.split(text) if norm(part)]


def split_chunks(sentence):
    # Keep clauses together up to 32 characters; a punctuation-free run longer
    # than that stays intact and is rejected if it actually exceeds frame cap.
    result, pending = [], ''
    for part in CLAUSES.split(sentence):
        if not norm(part):
            continue
        if pending and len(norm(pending + part)) > 32:
            result.append(pending)
            pending = ''
        pending += part
    if pending:
        result.append(pending)
    if ''.join(norm(part) for part in result) != norm(sentence):
        raise ValueError('Chunking lost text')
    return result


def load_questions(path, split, lock):
    raw = path.read_bytes()
    digest = string_sha(raw)
    if json.loads(lock.read_bytes())['sha256'].get(path.name) != digest:
        raise ValueError('Question digest mismatch')
    bank = json.loads(raw)
    if tuple(len(bank[key]) for key in ('short', 'swap', 'long')) != COUNTS[split]:
        raise ValueError('Question count mismatch')
    cases = [dict(row, kind='short') for row in bank['short']]
    for row in bank['swap']:
        for tag, prompt, words in zip('AB', row['prompts'], (row['words'], row['words'][::-1]), strict=True):
            wanted, other = map(norm, words)
            if not wanted or not other or norm(prompt).count(wanted) != 1 or other in norm(prompt):
                raise ValueError(f'Confounded swap: {row["id"]}-{tag}')
            cases.append({'id': row['id']+'-'+tag, 'pair': row['id'], 'kind': 'swap', 'text': prompt, 'words': words})
    for row in bank['long']:
        parts = split_sentences(row['text'])
        if len(parts) < 3 or ''.join(map(norm,parts)) != norm(row['text']):
            raise ValueError(f'Invalid paragraph: {row["id"]}')
        cases.append(dict(row, kind='long'))
    if len({row['id'] for row in cases}) != len(cases) or len({norm(row['text']) for row in cases}) != len(cases):
        raise ValueError('Duplicate held-out question')
    if any(not re.fullmatch(r'[a-z0-9-]+(?:-[AB])?', row['id']) for row in cases):
        raise ValueError('Invalid question id')
    return cases, digest


def load_model(checkpoint, cache):
    ck_sha = r.tp.sha256_file(checkpoint)
    receipt = json.loads(checkpoint.with_suffix('.json').read_bytes())
    if ck_sha != receipt['sha256']:
        raise ValueError('Checkpoint digest mismatch')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    data_sha = r.tp.sha256_file(cache)
    cfg = torch.load(cache, map_location='cpu', weights_only=True)
    if (state['cache_sha256'], state['vocab'], state['contract'], state['arm'], state['step']) != (
            data_sha, cfg['vocab'], r.old.CONTRACT, 'direct', receipt['step']):
        raise ValueError('Checkpoint/cache/decoder contract mismatch')
    if not torch.equal(cfg['center'], state['model']['center']) or not torch.equal(cfg['scale'], state['model']['scale']):
        raise ValueError('Checkpoint normalization mismatch')
    model = Model(Config(**state['config']), cfg['center'], cfg['scale']).eval()
    model.load_state_dict(state['model'], strict=True)
    vocab = cfg['vocab']
    if 'active_token_ids' in state:
        active = {int(i) for row in cfg['rows'] for i in row['tokens'].tolist()}
        if active != set(state['active_token_ids']):
            raise ValueError('Active pronunciation inventory disagrees with training cache')
        # Preserve embedding indices and the special IDs, but map unused rows
        # to unreachable symbols so the frontend rejects their pronunciations.
        vocab = [token if index < 2 or index in active else f'<inactive:{index}>'
                 for index, token in enumerate(vocab)]
    return model, vocab, {'checkpoint_sha256': ck_sha, 'cache_sha256': data_sha, 'step': state['step']}


def prepare_text(text, kind, vocab):
    from unicodedata import normalize, category
    raw = normalize('NFKC', text)
    invalid = sorted({ch for ch in raw if not ch.isspace() and not ('\u3400' <= ch <= '\u9fff') and not category(ch).startswith('P')})
    if invalid or not norm(text):
        return [], invalid or ['空文本']
    sentences = split_sentences(text) if kind == 'long' else [text]
    all_ids = []
    unknown = []
    for sentence in sentences:
        current = []
        for chunk in split_chunks(sentence) if kind == 'long' else [sentence]:
            ids = encode_text(chunk, vocab)
            characters = list(r.old.characters({'text': chunk}))
            unknown.extend(ch for ch, code in zip(characters, ids, strict=True) if code == r.UNK_ID)
            current.append(ids)
        all_ids.append(current)
    return all_ids, unknown


def write_wav(path, waves, sr, gap):
    silence = np.zeros(round(sr*gap), dtype=np.float32)
    pieces = [piece for i, wav in enumerate(waves) for piece in ((silence, wav) if i else (wav,))]
    combined = np.concatenate(pieces)
    with path.open('xb') as stream:
        r.sf.write(stream, combined, sr, format='WAV', subtype='PCM_16')
    return {'seconds': len(combined)/sr, 'peak': float(np.abs(combined).max()),
            'rail_samples': int((np.abs(combined) >= .9999).sum()), 'sha256': r.tp.sha256_file(path)}


@torch.inference_mode()
def render_case(case, model, vocab, decoder, voc, folder):
    ids_per_sentence, unknown = prepare_text(case['text'], case['kind'], vocab)
    if unknown:
        return {'rejected': 'unsupported_text', 'unsupported': unknown, 'segments': []}
    generated = []
    for sentence in ids_per_sentence:
        segments = []
        for ids in sentence:
            ids_tensor = torch.tensor([ids]); lens = torch.tensor([len(ids)])
            features, n, hit, durations, borrowed = model.generate(ids_tensor, lens, 'direct', cap=r.CAP)
            if bool(hit.item()):
                return {'rejected': 'frame_limit', 'duration_total': int(durations.sum()), 'segments': []}
            assert not borrowed and int(n) > 0 and bool(features.isfinite().all())
            segments.append((features, int(n)))
        generated.append(segments)
    sentence_wavs, sentence_paths = [], []
    metadata = None
    for i, sentence in enumerate(generated, 1):
        waves = []
        for j, (features, n) in enumerate(sentence, 1):
            path = folder / f'{case["id"]}-s{i:02d}-c{j:02d}.wav'
            if case['kind'] != 'long':
                path = folder / f'{case["id"]}.wav'
            metadata = r.render(decoder, voc, features, n, path)
            wav, sr = r.sf.read(path, dtype='float32')
            waves.append(wav)
        if case['kind'] == 'long':
            path = folder / f'{case["id"]}-s{i:02d}.wav'
            write_wav(path, waves, sr, .10)
            sentence_paths.append(path.name)
            sentence_wavs.append(r.sf.read(path, dtype='float32')[0])
    path = folder / f'{case["id"]}.wav'
    if case['kind'] == 'long':
        metadata = write_wav(path, sentence_wavs, sr, .19)
    else:
        metadata = {**metadata, 'peak': float(np.abs(wav).max()), 'rail_samples': int((np.abs(wav) >= .9999).sum())}
    return {'audio': path.name, 'segments': sentence_paths, 'sound': metadata}


def transcribe(asr, audio, score_folder, names):
    out = {}
    for start in range(0, len(names), 2):
        batch = names[start:start+2]
        paths = []
        for name in batch:
            wav = c.read_mono(audio / name, 16000)
            path = score_folder / name
            r.sf.write(path, c.loudness_match(wav), 16000, subtype='PCM_16')
            paths.append(path)
        for name, result in zip(batch, asr.transcribe(paths), strict=True):
            r.require(result['error'] is None and isinstance(result['text'], str), f'ASR failed: {name}')
            out[name] = result['text']
    return out


def score_row(row, texts):
    reference = norm(row['text'])
    recognized = norm(texts.get(row.get('audio'), ''))
    row['chars'] = len(reference)
    row['score'] = c.edit_counts(reference, recognized)
    if row['kind'] == 'swap':
        wanted, other = map(norm, row['words'])
        row['target_only'] = wanted in recognized and other not in recognized
    if row['kind'] != 'long':
        return
    expected = list(map(norm, split_sentences(row['text'])))
    actual = [norm(texts[key]) for key in row['segments']] if row['segments'] else ['']*len(expected)
    row['sentence_edits'] = [c.edit_counts(a, b)['edit_distance'] for a,b in zip(expected, actual, strict=True)]
    # Machine flags for review, not perceptual judgments. A whole-sentence
    # near-superposition or 80% deletions in its isolated rendered section
    # is noteworthy; clipping-frame rejection is tracked separately.
    row['suspected_missing'] = [i for i,(a,b) in enumerate(zip(expected,actual,strict=True),1)
        if c.edit_counts(a,b)['deletions']*5 >= len(a)*4]
    row['suspected_repeat'] = [i for i,a in enumerate(expected,1) if len(a) >= 6 and recognized.count(a) > reference.count(a)]
    row['suspected_tail'] = bool(row['suspected_missing'] and row['suspected_missing'][-1] == len(expected))


def aggregate(rows):
    result = {}
    for kind in ('short', 'swap', 'long'):
        selected = [row for row in rows if row['kind']==kind]
        result[kind] = {'n': len(selected), 'edits': sum(x['score']['edit_distance'] for x in selected),
            'chars': sum(x['chars'] for x in selected), 'rejected': sum('rejected' in x for x in selected),
            'unknown_cases': sum('unsupported' in x for x in selected),
            'frame_limit': sum(x.get('rejected') == 'frame_limit' for x in selected)}
    pairs = {}
    for row in rows:
        if row['kind'] == 'swap':
            pairs[row['pair']] = pairs.get(row['pair'], True) and row['target_only']
    result['swap_pairs'] = pairs
    result['long_flags'] = {row['id']: {'missing': row['suspected_missing'], 'repeat': row['suspected_repeat'],
        'tail': row['suspected_tail'], 'rejected': row.get('rejected')} for row in rows if row['kind']=='long'}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data', type=Path, default=BASE)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=COUNTS, default='development')
    p.add_argument('--questions', type=Path)
    p.add_argument('--lock', type=Path, default=RUN/'LOCK-RECEIPT.json')
    p.add_argument('--selection', type=Path)
    p.add_argument('--text', help='Synthesize supplied text without machine scoring')
    args = p.parse_args()
    os.umask(0o077)
    if not args.out.resolve().is_relative_to(RUN) or torch.version.cuda is not None:
        p.error('Use the CPU runtime and a new private run folder')
    torch.set_num_threads(6); torch.set_num_interop_threads(1)
    model, vocab, ident = load_model(args.checkpoint, args.data)
    release_sha = None
    if args.text is None:
        if args.questions is None:
            p.error('--questions required in scoring mode')
        if args.split == 'final':
            if not args.selection or args.selection.resolve() != RUN/'FINAL-RELEASE.json' or args.out.resolve() != RUN/'final-retained':
                p.error('Final scoring requires the one-time release receipt and fixed private output')
            release = json.loads(args.selection.read_bytes())
            if (release['retained_sha256'], release['bank_sha256'], release['evaluator_sha256'], release['decision_sha256']) != (
                    ident['checkpoint_sha256'], r.tp.sha256_file(args.questions), r.tp.sha256_file(Path(__file__)),
                    r.tp.sha256_file(RUN/'coverage-decision.json')):
                p.error('Final release receipt does not match checkpoint, bank, scorer or decision')
            release_sha = r.tp.sha256_file(args.selection)
        cases, bank_sha = load_questions(args.questions, args.split, args.lock)
    else:
        cases, bank_sha = [{'id':'synthesis','kind':'long','text':args.text}], None
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    audio = args.out/'audio'; audio.mkdir()
    started = time.monotonic()
    decoder, voc = r.load_voc_and_decoder()
    rows = [dict(case, **render_case(case, model, vocab, decoder, voc, audio)) for case in cases]
    del decoder, voc
    if args.text is not None:
        r.tp.atomic_json(args.out/'synthesis.json', rows[0] | ident)
        if 'rejected' in rows[0]:
            raise SystemExit(f'未生成：{rows[0]["rejected"]}；不支持的文字：{"、".join(rows[0].get("unsupported", []))}')
        return
    score_folder = args.out/'score-input'; score_folder.mkdir()
    asr = c.VerifiedASR(repo=c.find_repo(ROOT, None), model_dir=ROOT/'模型/ASR-project-verified-001',
        device='cpu', dtype='float32', batch_size=2, max_new_tokens=256, language='Chinese')
    asr.load()
    names = [name for row in rows if 'audio' in row for name in [row['audio'], *row['segments']]]
    transcripts = transcribe(asr, audio, score_folder, names)
    for row in rows:
        score_row(row, transcripts)
    r.tp.atomic_json(args.out/'transcripts-private.json', transcripts)
    r.tp.atomic_json(args.out/'scores-private.json', rows)
    result = {**ident, 'status':'completed', 'split':args.split, 'question_sha256':bank_sha,
        'evaluator_sha256':r.tp.sha256_file(Path(__file__)), 'seconds':time.monotonic()-started, 'aggregates':aggregate(rows),
        'scope':'text only; unsupported cases count as deletions; machine flags are not human reviews'}
    if release_sha:
        result['release_sha256'] = release_sha
    r.tp.atomic_json(args.out/'summary.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
