#!/usr/bin/env python3
"""Render fixed stage-2 features through several stage-3 Mel decoders.

The stage-2 model and its predicted 768-d features are generated once; each
decoder then receives exactly the same features and renders audio.  Reports
spectral/pause metrics against the real development audio and pinned CAM++
speaker similarity.  Private audio stays on the server; only aggregates are
written to the requested JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path('/data/wsl/语音信息合成')
sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

CODE = ROOT / '实验/第二步大数据探索-T28-001/code'
T23 = ROOT / '实验/新二续练-T23-001'
TRIAL = ROOT / '实验/第二步开发试跑-YxdwIB'
PAIR = ROOT / '实验/整句续练对照-001'
SIP = ROOT / '程序/SIP-VoiceClone'
T29 = ROOT / '实验/第三步扩量长训-T29-001'
sys.path[:0] = [str(CODE), str(T23), str(TRIAL), str(PAIR), str(SIP), str(T29)]

import spectral  # noqa: E402
import compare as c  # noqa: E402
import score_text as st  # noqa: E402
from score_large import load_model  # noqa: E402
from tts.mel import MEL_SAMPLE_RATE, MelDecoder, MelDecoderConfig, estimate_mel_lengths, load_vocos  # noqa: E402

CASES = PAIR / 'cases.jsonl'
SPEAKER_REPO = ROOT / '程序/UCAS-Speech-Dataset'
SPEAKER_MODEL = ROOT / '模型/campplus'
SPEAKER_TEMPLATE = SPEAKER_REPO / '说话声纹.json'


def percent(value, default=None):
    return float(value) if value is not None and np.isfinite(value) else default


def median(values):
    clean = [value for value in values if value is not None and np.isfinite(value)]
    return float(statistics.median(clean)) if clean else None


def load_decoder(path: Path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = MelDecoder(MelDecoderConfig(**state['model_config'])).eval().requires_grad_(False)
    model.load_state_dict(state['model'], strict=True)
    return model, state.get('update'), state['model_config']


@torch.inference_mode()
def render(decoder, vocoder, features, frames):
    n = torch.tensor([frames])
    mel_lengths = estimate_mel_lengths(n)
    mel = decoder(features[:, :frames, :], n, mel_lengths, int(mel_lengths.max()),
                  first_frame_seconds=st.r.old.CONTRACT['first_frame_seconds'],
                  frame_step_seconds=st.r.old.CONTRACT['frame_step_seconds'])
    wave = vocoder.decode(mel.transpose(1, 2).contiguous()).squeeze(0).clamp(-1, 1)
    if not bool(wave.isfinite().all()) or wave.numel() == 0 or float(wave.abs().max()) <= 0:
        raise ValueError('invalid rendered audio')
    return wave.cpu().numpy()


def audio_stats(original, prediction):
    usable = min(len(original), len(prediction))
    original, prediction = original[:usable], prediction[:usable]
    mask = spectral.active_mask(original)
    rms = {'original': spectral.rms_frames(original), 'prediction': spectral.rms_frames(prediction)}
    original_db = 20 * np.log10(np.maximum(rms['original'], 1e-20))
    pmask = spectral.runs(original_db <= -45, 5)
    smask = spectral.runs(original_db >= max(np.percentile(original_db, 80) - 20, -50), 5)
    stats = {}
    for name, wave in (('original', original), ('prediction', prediction)):
        mag = spectral.stft_mag(wave)
        stats[name] = {
            'variation': spectral.temporal_variation(mag, mask, (300, 8000)),
            'variation_2_4k': spectral.temporal_variation(mag, mask, (2000, 4000)),
            'band_props': spectral.band_props(mag, mask),
        }
        if pmask.sum() >= 3 and smask.sum() >= 3:
            stats[name]['pause_rel_db'] = float(10 * np.log10(
                max(np.mean(rms[name][pmask] ** 2), 1e-30) / max(np.mean(rms[name][smask] ** 2), 1e-30)))
    result = {
        'variation_ratio': stats['prediction']['variation'] / stats['original']['variation'],
        'band_2_4k_delta_db': 10 * np.log10(
            max(stats['prediction']['band_props']['2000-4000'], 1e-20)
            / max(stats['original']['band_props']['2000-4000'], 1e-20)),
        'seconds': usable / MEL_SAMPLE_RATE,
    }
    if 'pause_rel_db' in stats['prediction'] and 'pause_rel_db' in stats['original']:
        result['pause_delta_db'] = stats['prediction']['pause_rel_db'] - stats['original']['pause_rel_db']
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', required=True,
                        help='NAME=CHECKPOINT:CACHE (repeatable)')
    parser.add_argument('--decoder', action='append', required=True,
                        help='NAME=CHECKPOINT (repeatable)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)

    cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
    if args.limit:
        cases = cases[:args.limit]

    models = []
    for value in args.model:
        name, rest = value.split('=', 1)
        checkpoint, cache = rest.rsplit(':', 1)
        model, cache_data, ident = load_model(Path(checkpoint), Path(cache))
        models.append((name, model, cache_data['vocab'], ident))
    decoders = []
    for value in args.decoder:
        name, checkpoint = value.split('=', 1)
        decoder, update, config = load_decoder(Path(checkpoint))
        decoders.append((name, decoder, update, config))
    vocoder = load_vocos()

    speaker_model, templates = c.load_speaker(SPEAKER_REPO, SPEAKER_MODEL, SPEAKER_TEMPLATE)
    from voicedata.sv import score_embeddings

    def speaker_cosine(wave16):
        with tempfile.NamedTemporaryFile(dir=args.out, suffix='.wav', delete=False) as handle:
            path = Path(handle.name)
        try:
            sf.write(path, c.loudness_match(wave16), 16000, subtype='PCM_16')
            emb = speaker_model.embed([path])
            value, _ = score_embeddings(emb, templates)
            return float(np.clip(value[0], -1, 1))
        finally:
            path.unlink(missing_ok=True)

    audio_dir = args.out / 'audio'
    audio_dir.mkdir()
    rows = []
    for case in cases:
        real24 = c.read_mono(case['audio'], MEL_SAMPLE_RATE)
        real16 = c.read_mono(case['audio'], 16000)
        real_spk = speaker_cosine(real16)
        for model_name, model, vocab, ident in models:
            ids_per_sentence, unknown = st.prepare_text(case['text'], 'short', vocab)
            if unknown or len(ids_per_sentence) != 1 or len(ids_per_sentence[0]) != 1:
                rows.append({'case': case['segment_id'], 'model': model_name,
                             'rejected': 'unsupported' if unknown else 'chunking',
                             'unknown': unknown})
                continue
            ids = ids_per_sentence[0][0]
            tokens = torch.tensor([ids])
            lengths = torch.tensor([len(ids)])
            features, frames, hit, durations, _ = model.generate(tokens, lengths, 'direct', cap=640)
            frames = int(frames)
            if bool(hit):
                rows.append({'case': case['segment_id'], 'model': model_name, 'rejected': 'frame_limit'})
                continue
            for decoder_name, decoder, update, config in decoders:
                wave = render(decoder, vocoder, features, frames)
                path = audio_dir / f'{case["segment_id"]}-{model_name}-{decoder_name}.wav'
                sf.write(path, wave, MEL_SAMPLE_RATE, subtype='PCM_16')
                wave16 = c.read_mono(path, 16000)
                stats = audio_stats(real24, wave)
                pred_spk = speaker_cosine(wave16)
                stats.update({
                    'case': case['segment_id'], 'model': model_name, 'decoder': decoder_name,
                    'duration_s': case['duration_s'],
                    'frames': frames,
                    'speaker_template': pred_spk,
                    'speaker_real_template': real_spk,
                    'speaker_minus_real': pred_spk - real_spk,
                    'decoder_update': update, 'decoder_config': config,
                })
                rows.append(stats)
                print(json.dumps({k: stats[k] for k in ('case', 'model', 'decoder', 'variation_ratio',
                                                       'band_2_4k_delta_db', 'speaker_template')}, ensure_ascii=False), flush=True)
    summary = {}
    for model_name, _, _, _ in models:
        for decoder_name, _, update, config in decoders:
            selected = [row for row in rows if row.get('model') == model_name and row.get('decoder') == decoder_name]
            summary[f'{model_name}/{decoder_name}'] = {
                'cases': len(selected),
                'rejected': sum('rejected' in row for row in selected),
                'variation_ratio_median': median([row.get('variation_ratio') for row in selected]),
                'band_2_4k_delta_db_median': median([row.get('band_2_4k_delta_db') for row in selected]),
                'pause_delta_db_median': median([row.get('pause_delta_db') for row in selected]),
                'speaker_template_median': median([row.get('speaker_template') for row in selected]),
                'speaker_minus_real_median': median([row.get('speaker_minus_real') for row in selected]),
                'decoder_update': update, 'decoder_config': config,
            }
    result = {'status': 'completed', 'cases': len(cases), 'models': [m[0] for m in models],
              'decoders': [d[0] for d in decoders], 'summary': summary, 'rows': rows,
              'scope': 'same stage-2 features through multiple stage-3 decoders; development cases only'}
    (args.out / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
