"""Frozen attention intervention: read assigned text slots, never update weights."""
import argparse
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
import sys
import time

CK_SHA = '6e28569ccebe38bec07dcf19c82aa938bb904f9e252b933038cdef68659e45dd'
PAIR_SHA = 'b00dcc6974b8ed0ffcefe6c22901f767c023b3b5c6d736724420917548280065'
MFA_SHA = '39840407a7ac43475352b053ba15b091a27d4efccebaaae3e42e9a51ee555e88'
FIXED_SHA = '44cef26cfdbc6298fff9f77e349bb2e12d7a0a21331174a3f31a9373adb4d53c'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.root.resolve() != Path('/data/wsl/语音信息合成'):
        raise ValueError('Pinned private root required')
    os.umask(0o077)
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.dont_write_bytecode = True
    exp = a.root / '实验'
    sys.path.insert(0, str(exp / '第二步文字接续-PoBen5'))
    import run_text as r
    import compare as c
    t = r.torch
    r.require(t.version.cuda is None, 'CPU-only required')
    t.set_num_threads(6)
    t.set_num_interop_threads(1)
    ck = exp / '旧二扩量-14MK2H/snapshots/text-38400.pt'
    r.require(r.tp.sha256_file(ck) == CK_SHA, 'Checkpoint changed')
    pairs_path = exp / '旧二换词-SeQPdc/protocol.json'
    mfa_path = exp / '细标时对照-TnFFoA/mfa-raw.json'
    fixed_path = exp / '细标时对照-TnFFoA/fixed/cases.json'
    for path, digest in ((pairs_path, PAIR_SHA), (mfa_path, MFA_SHA), (fixed_path, FIXED_SHA)):
        r.require(r.tp.sha256_file(path) == digest, 'Timing protocol changed')
    pairs = json.loads(pairs_path.read_bytes())['pairs']
    mfa = json.loads(mfa_path.read_bytes())
    fixed = {item['id']: item for item in json.loads(fixed_path.read_bytes()) if item['group'] == 'dev'}
    crop_run = exp / '截断前序追因-001/run-crop-006'
    crop_summary = {pair['id']: pair for pair in json.loads((crop_run / 'summary.json').read_bytes())['pairs']}
    model, vocab = r.reload(ck)
    model.eval().requires_grad_(False)
    r.require(r.tp.sha256_file(Path(inspect.getfile(type(model)))) == '3aa5e52e35118cad2346a7279f8ba53b7bc912f12cb96e750748227439fbb386', 'Imported model source changed')
    decoder, voc = r.load_voc_and_decoder()
    r.tp.atomic_json(a.out / 'protocol.json', {
        'checkpoint_sha256': CK_SHA, 'script_sha256': r.tp.sha256_file(Path(__file__)),
        'pairs_sha256': PAIR_SHA, 'mfa_sha256': MFA_SHA, 'fixed_sha256': FIXED_SHA,
        'crop_run': str(crop_run), 'threads': 6, 'checkpoint_updates': 0,
        'schedule': 'each original frame centre assigned nearest original MFA character span and fixed token slot; identical schedule for original/replacement texts',
        'arms': {'cropped_forced': 'cropped real prefix, forced text slot read, gain1',
                 'cropped_forced_gain4': 'same plus cross-attention output gain4',
                 'zero_forced': 'no acoustic prefix, forced text slot read, original total length'},
        'baseline': 'previous cropped default rollout, identical frozen input tensors',
        'scope': 'borrowed true total length and original machine character times; not pure-text synthesis score; no target future acoustic feedback',
        'decision': 'forced read success would identify alignment as actionable; numeric changes alone not correct pronunciation',
    })
    (a.out / 'audio').mkdir()
    (a.out / 'score-input').mkdir()

    @contextmanager
    def forced_read(slots, token_count, gain):
        handles = []
        def restrict(module, inputs, kwargs):
            q = inputs[0]
            mask = t.ones(q.shape[1], token_count, dtype=t.bool)
            mask[t.arange(q.shape[1]), slots[:q.shape[1]]] = False
            kwargs = dict(kwargs, attn_mask=mask, need_weights=False)
            return inputs, kwargs
        def amplify(module, inputs, output):
            return output[0] * gain, output[1]
        try:
            for layer in model.decoder.layers:
                handles.append(layer.multihead_attn.register_forward_pre_hook(restrict, with_kwargs=True))
                if gain != 1:
                    handles.append(layer.multihead_attn.register_forward_hook(amplify))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def rollout(ids, prefix, n):
        if ids.shape[0] > 1:
            return t.cat([rollout(ids[i:i + 1], prefix, n) for i in range(ids.shape[0])], dim=0)
        sizes = t.tensor([ids.shape[1]] * ids.shape[0])
        memory, padding = model._encode(ids, sizes)
        history = t.zeros(ids.shape[0], n + 1, 768)
        k = prefix.shape[0]
        history[:, 1:k + 1] = prefix
        mask = t.arange(n)[None, :] > t.arange(n)[:, None]
        for j in range(k, n):
            hidden = model._decode(history[:, :j + 1], memory, padding, mask[:j + 1, :j + 1])[:, -1]
            history[:, j + 1] = model.frame_output(hidden)
        return history[:, 1:]

    outcomes, saved = [], {}
    receipt = {'status': 'failed', 'checkpoint_updates': 0}
    started = time.monotonic()
    try:
        with t.inference_mode():
            for pair in pairs:
                key = pair['id']
                data_path = crop_run / 'tensors' / f'{key}.pt'
                r.require(r.tp.sha256_file(data_path) == crop_summary[key]['tensor_sha256'], 'Crop tensors changed')
                data = t.load(data_path, map_location='cpu', weights_only=True)
                target, prefix, ids = data['target'], data['cropped'], data['ids']
                n, k = target.shape[0], prefix.shape[0]
                fixed_key = f'dev-{int(key):02d}'
                spec = fixed[fixed_key]
                spans = mfa[fixed_key]['spans']
                r.require(len(spans) == len(spec['slots']) and ''.join(span[2] for span in spans) == spec['text'], 'Character timing mismatch')
                times = r.old.CONTRACT['first_frame_seconds'] + t.arange(n) * r.old.CONTRACT['frame_step_seconds']
                starts, ends = t.tensor([v[0] for v in spans]), t.tensor([v[1] for v in spans])
                distances = (starts[None, :] - times[:, None]).clamp_min(0) + (times[:, None] - ends[None, :]).clamp_min(0)
                slots = t.tensor(spec['slots'])[distances.argmin(-1)]
                r.require(int(slots.min()) >= 0 and int(slots.max()) < ids.shape[1], 'Slot outside text')
                baseline = rollout(ids, prefix, n)
                t.testing.assert_close(baseline, data['rollout'], atol=2e-5, rtol=2e-5)
                variants = {'cropped_default': baseline}
                for name, gain, begin in (('cropped_forced', 1, prefix), ('cropped_forced_gain4', 4, prefix),
                                          ('zero_forced', 1, prefix[:0])):
                    with forced_read(slots, ids.shape[1], gain):
                        variants[name] = rollout(ids, begin, n)
                    t.testing.assert_close(rollout(ids, prefix, n), baseline, atol=1e-7, rtol=1e-7)
                word_start, word_end = pair['seconds_intersection']
                word = (times >= word_start) & (times < word_end)
                numeric, audio = {}, {}
                real = r.render(decoder, voc, target.unsqueeze(0), n, a.out / 'audio' / f'{key}-real.wav')
                r.require(real['sha256'] == crop_summary[key]['audio_sha256']['real_control'], 'Real control changed')
                audio['real_control'] = real
                for name, prediction in variants.items():
                    r.require(prediction.shape == (2, n, 768) and bool(prediction.isfinite().all()), 'Invalid paired prediction')
                    numeric[name] = {'word_pair_mae': float((prediction[0, word] - prediction[1, word]).abs().mean()),
                                     'original_word_mae_to_real': float((prediction[0, word] - target[word]).abs().mean()),
                                     'original_suffix_mae_to_real': float((prediction[0, k:] - target[k:]).abs().mean())}
                    for index, branch in enumerate(('A', 'B')):
                        track = f'{name}_{branch}'
                        audio[track] = r.render(decoder, voc, prediction[index:index + 1], n, a.out / 'audio' / f'{key}-{track}.wav')
                outcomes.append({'id': key, 'words': pair['words'], 'frames': n, 'prefix_frames': k,
                                 'slot_mapping': slots.tolist(), 'metrics': numeric, 'audio': audio})
                saved[key] = {'variants': variants, 'ids': ids, 'slots': slots}
                print(f'GENERATED {key}', flush=True)
        r.tp.atomic_torch_save(a.out / 'tensors.pt', saved)
        del model, decoder, voc, saved
        asr = c.VerifiedASR(repo=c.find_repo(a.root, None), model_dir=a.root / '模型/ASR-project-verified-001',
                            device='cpu', dtype='float32', batch_size=2, max_new_tokens=256, language='Chinese')
        asr.load()
        private = []
        for row, pair in zip(outcomes, pairs, strict=True):
            paths = []
            for name, meta in row['audio'].items():
                wave = c.read_mono(meta['path'], 16000)
                path = a.out / 'score-input' / f'{row["id"]}-{name}.wav'
                r.sf.write(path, c.loudness_match(wave), 16000, subtype='PCM_16')
                paths.append(path)
            raw = asr.transcribe(paths)
            row['score'] = {}
            for name, item in zip(row['audio'], raw, strict=True):
                r.require(item['error'] is None and isinstance(item['text'], str), 'ASR failed')
                normalized = c.normalize_text(item['text'])
                index = int(name.endswith('_B'))
                wanted, other = c.normalize_text(pair['words'][index]), c.normalize_text(pair['words'][1 - index])
                row['score'][name] = {'target_present': wanted in normalized, 'other_present': other in normalized,
                                      'target_only': wanted in normalized and other not in normalized,
                                      **c.edit_counts(c.normalize_text(pair['prompts'][index]), normalized)}
            private.append({'id': row['id'], 'tracks': dict(zip(row['audio'], raw, strict=True))})
            print(f'SCORED {row["id"]}', flush=True)
        r.tp.atomic_json(a.out / 'transcripts-private.json', private)
        counts = {name: sum(row['score'][name]['target_only'] for row in outcomes) for name in outcomes[0]['score']}
        r.tp.atomic_json(a.out / 'summary.json', {'status': 'completed', 'pairs': outcomes, 'counts': counts, 'checkpoint_updates': 0})
        r.require(r.tp.sha256_file(ck) == CK_SHA, 'Weights changed')
        receipt['status'] = 'completed'
    except BaseException as error:
        receipt['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        receipt['seconds'] = time.monotonic() - started
        r.tp.atomic_json(a.out / 'exit.json', receipt)


if __name__ == '__main__':
    main()
