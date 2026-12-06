"""Causal text removal and real-history refresh diagnostic; frozen weights only."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

CK_SHA = '6e28569ccebe38bec07dcf19c82aa938bb904f9e252b933038cdef68659e45dd'
HORIZONS = (1, 2, 4, 8, 16, 32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.root != Path('/data/wsl/语音信息合成'):
        raise ValueError('Pinned private root required')
    os.umask(0o077)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ[key] = '1'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.root / '实验/第二步文字接续-PoBen5'))
    import run_text as r
    import compare as c
    t = r.torch
    r.require(t.version.cuda is None and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only required')
    t.set_num_threads(6)
    t.set_num_interop_threads(1)
    exp = args.root / '实验'
    ck = exp / '旧二扩量-14MK2H/snapshots/text-38400.pt'
    r.require(r.tp.sha256_file(ck) == CK_SHA, 'Wrong checkpoint')
    plans_path = exp / '旧二换词-SeQPdc/protocol.json'
    r.require(r.tp.sha256_file(plans_path) == 'b00dcc6974b8ed0ffcefe6c22901f767c023b3b5c6d736724420917548280065', 'Pair protocol changed')
    plans = json.loads(plans_path.read_bytes())['pairs']
    dev = r.manifest(r.old.DEV)
    model, vocab = r.reload(ck)
    model.requires_grad_(False)
    decoder, voc = r.load_voc_and_decoder()
    hub = r.load_hub()
    (args.out / 'audio').mkdir()
    (args.out / 'score-input').mkdir()
    r.tp.atomic_json(args.out / 'protocol.json', {
        'checkpoint_sha256': CK_SHA, 'script_sha256': r.tp.sha256_file(Path(__file__)),
        'text_source_sha256': r.tp.sha256_file(args.root / '程序/SIP-VoiceClone/tts/text.py'),
        'pair_protocol_sha256': r.tp.sha256_file(plans_path), 'horizons': HORIZONS,
        'shuffle_seeds': list(range(5)), 'threads': 6, 'checkpoint_updates': 0,
        'diagnostic': 'full real encoded history with blockwise predicted replacement, hence lexical/context leakage allowed; not clean prefix or pure text',
        'decision': 'if no-text real history recovers words, recovery cannot prove text reading; increased refresh gap causing degraded features/audio isolates dependence on acoustic refresh',
        'no_text': 'zero both decoder cross-attention output contributions using removable runtime hooks; no weight edits; potentially out-of-distribution intervention',
    })

    @contextmanager
    def remove_text():
        handles = []
        def zero(module, inputs, output):
            return (t.zeros_like(output[0]), output[1])
        try:
            for layer in model.decoder.layers:
                handles.append(layer.multihead_attn.register_forward_hook(zero))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def forward(ids, target):
        return model(ids, t.tensor([ids.shape[1]]), target, t.tensor([target.shape[1]])).prediction

    def rollout(ids, target, horizon):
        n = target.shape[1]
        memory, padding = model._encode(ids, t.tensor([ids.shape[1]]))
        mask = t.arange(n)[None, :] > t.arange(n)[:, None]
        output = t.zeros_like(target)
        for start in range(0, n, horizon):
            history = t.cat((t.zeros_like(target[:, :1]), target[:, :start]), dim=1)
            for position in range(start, min(start + horizon, n)):
                hidden = model._decode(history, memory, padding, mask[:position + 1, :position + 1])[:, -1]
                value = model.frame_output(hidden)
                output[:, position] = value
                history = t.cat((history, value.unsqueeze(1)), dim=1)
        return output

    outcomes, tensors, raw_transcripts = [], {}, []
    receipt = {'status': 'failed', 'checkpoint_updates': 0}
    started = time.monotonic()
    try:
        with t.inference_mode():
            for plan in plans:
                key = plan['id']
                row = dev[int(key) - 1]
                target = r.encode(hub, row, development=True).unsqueeze(0)
                ids = t.tensor([vocab.encode(row['text'])])
                n = target.shape[1]
                correct = forward(ids, target)
                shuffled = []
                predictions = {}
                punctuation = {',', '.', '?', '!', ';', ':', "'", '-', '<space>'}
                positions = [j for j, token in enumerate(ids[0].tolist()) if vocab.tokens[token] not in punctuation]
                for seed in range(5):
                    values = [int(ids[0, j]) for j in positions]
                    random.Random(seed).shuffle(values)
                    other = ids.clone()
                    other[0, positions] = t.tensor(values)
                    prediction = forward(other, target)
                    shuffled.append({'seed': seed, 'mae': float((prediction - target).abs().mean()),
                                     'prediction_delta': float((prediction - correct).abs().mean())})
                    if seed == 0:
                        predictions['shuffled_seed0'] = prediction
                with remove_text():
                    no_text = forward(ids, target)
                    no_text_other = forward(t.ones_like(ids), target)
                t.testing.assert_close(no_text, no_text_other, atol=1e-7, rtol=1e-7)
                predictions['no_text'] = no_text
                horizons = {}
                for horizon in HORIZONS:
                    prediction = rollout(ids, target, horizon)
                    if horizon == 1:
                        t.testing.assert_close(prediction, correct, atol=2e-5, rtol=2e-5)
                    horizons[str(horizon)] = {'mae': float((prediction - target).abs().mean())}
                    if horizon in (1, 4, 16, 32):
                        predictions[f'refresh_{horizon}'] = prediction
                with remove_text():
                    predictions['no_text_refresh_16'] = rollout(ids, target, 16)
                audio = {'real_control': r.render(decoder, voc, target, n, args.out / 'audio' / f'{key}-real.wav')}
                archive = json.loads((exp / '旧二扩量-14MK2H/step-38400/generation.json').read_bytes())['rows'][int(key) - 1]['tracks']['real_features']
                r.require(audio['real_control']['sha256'] == archive['sha256'], 'Real control changed')
                for name, value in predictions.items():
                    audio[name] = r.render(decoder, voc, value, n, args.out / 'audio' / f'{key}-{name}.wav')
                outcomes.append({'id': key, 'scene': plan['scene'], 'words': plan['words'], 'frames': n,
                                 'correct_mae': float((correct - target).abs().mean()),
                                 'no_text_mae': float((no_text - target).abs().mean()),
                                 'no_text_two_inputs_max_abs': float((no_text - no_text_other).abs().max()),
                                 'shuffled': shuffled, 'horizons': horizons, 'audio': audio})
                tensors[key] = {'target': target, 'correct': correct, 'predictions': predictions}
                print(f'GENERATED {key}', flush=True)
        r.tp.atomic_torch_save(args.out / 'tensors.pt', tensors)
        hub.close()
        del model, decoder, voc, tensors
        asr = c.VerifiedASR(repo=c.find_repo(args.root, None), model_dir=args.root / '模型/ASR-project-verified-001',
                            device='cpu', dtype='float32', batch_size=2, max_new_tokens=256, language='Chinese')
        asr.load()
        for outcome, plan in zip(outcomes, plans, strict=True):
            paths = []
            for name, meta in outcome['audio'].items():
                wave = c.read_mono(meta['path'], 16000)
                path = args.out / 'score-input' / f'{outcome["id"]}-{name}.wav'
                r.sf.write(path, c.loudness_match(wave), 16000, subtype='PCM_16')
                paths.append(path)
            raw = asr.transcribe(paths)
            score = {}
            for name, item in zip(outcome['audio'], raw, strict=True):
                r.require(item['error'] is None and isinstance(item['text'], str), 'ASR failed')
                text = c.normalize_text(item['text'])
                wanted, other = map(c.normalize_text, plan['words'])
                score[name] = {'target_present': wanted in text, 'other_present': other in text,
                               'target_only': wanted in text and other not in text,
                               **c.edit_counts(c.normalize_text(plan['prompts'][0]), text)}
            outcome['score'] = score
            raw_transcripts.append({'id': outcome['id'], 'tracks': dict(zip(outcome['audio'], raw, strict=True))})
            print(f'SCORED {outcome["id"]}', flush=True)
        r.tp.atomic_json(args.out / 'transcripts-private.json', raw_transcripts)
        counts = {name: sum(outcome['score'][name]['target_only'] for outcome in outcomes) for name in outcomes[0]['score']}
        r.tp.atomic_json(args.out / 'summary.json', {'status': 'completed', 'pairs': outcomes, 'counts': counts, 'checkpoint_updates': 0})
        r.require(r.tp.sha256_file(ck) == CK_SHA, 'Checkpoint changed')
        receipt['status'] = 'completed'
    except BaseException as error:
        receipt['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        hub.close()
        receipt['seconds'] = time.monotonic() - started
        r.tp.atomic_json(args.out / 'exit.json', receipt)


if __name__ == '__main__':
    main()
