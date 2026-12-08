#!/usr/bin/env python3
"""Score a punctuation-aware stage-2 model on the pinned development bank.

The model cache and checkpoint must contain punctuation tokens.  Text is
tokenized with the same ``tts.text.tokenize_text`` used to build the cache, so
commas/periods/question marks reach the model instead of being stripped.
Long paragraphs are split only at sentence breaks; commas stay inside the
generated sentence, letting the model produce its own internal pauses.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/data/wsl/语音信息合成')
T28 = ROOT / '实验/第二步大数据探索-T28-001'
sys.path.insert(0, str(T28 / 'code'))
sys.path.insert(0, str(ROOT / '程序/SIP-VoiceClone'))

import score_large as S  # noqa: E402
from tts.text import UNK_ID, tokenize_text  # noqa: E402


def encode_punct(text: str, index: dict[str, int]) -> tuple[list[int], list[str]]:
    ids, unknown = [], []
    for token in tokenize_text(text):
        code = index.get(token, UNK_ID)
        ids.append(code)
        if code == UNK_ID:
            unknown.append(token)
    return ids, unknown


def prepare_text_punct(text: str, kind: str, vocab: list[str]):
    index = {token: number for number, token in enumerate(vocab)}
    if kind == 'long':
        sentences = S.base.split_sentences(text)
        output, unknown = [], []
        for sentence in sentences:
            ids, missing = encode_punct(sentence, index)
            output.append([ids])
            unknown.extend(missing)
        return output, unknown
    ids, unknown = encode_punct(text, index)
    return [[ids]], unknown


def render_case_punct(case, model, vocab, decoder, voc, folder):
    ids_per_sentence, unknown = prepare_text_punct(case['text'], case['kind'], vocab)
    if unknown:
        return {'rejected': 'unsupported_text', 'unsupported': unknown, 'segments': []}
    generated = []
    for sentence in ids_per_sentence:
        segments = []
        for ids in sentence:
            if not ids:
                return {'rejected': 'empty_text', 'segments': []}
            ids_tensor = torch.tensor([ids])
            lens = torch.tensor([len(ids)])
            features, n, hit, durations, borrowed = model.generate(ids_tensor, lens, 'direct', cap=S.base.r.CAP)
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
            metadata = S.base.r.render(decoder, voc, features, n, path)
            wav, sr = S.base.r.sf.read(path, dtype='float32')
            waves.append(wav)
        if case['kind'] == 'long':
            path = folder / f'{case["id"]}-s{i:02d}.wav'
            S.base.write_wav(path, waves, sr, .10)
            sentence_paths.append(path.name)
            sentence_wavs.append(S.base.r.sf.read(path, dtype='float32')[0])
    path = folder / f'{case["id"]}.wav'
    if case['kind'] == 'long':
        metadata = S.base.write_wav(path, sentence_wavs, sr, .19)
    else:
        metadata = {**metadata, 'peak': float(np.abs(wav).max()),
                    'rail_samples': int((np.abs(wav) >= .9999).sum())}
    return {'audio': path.name, 'segments': sentence_paths, 'sound': metadata}


def main() -> int:
    S.base.render_case = render_case_punct
    return S.main()


if __name__ == '__main__':
    raise SystemExit(main())
