"""Frozen crop diagnosis: early-waveform crop before stage①, paired A/B rollout, same③ render, Qwen scoring.

CLI: --root <project root> --out <isolated experiment dir>.

No training, no weight updates. No original future acoustic values reach stage② except the explicitly
labeled full-real-teacher diagnostic arm. All borrowed-real audio is a diagnostic, not a phonetic proof.
Crop rule: cutoff = (earliest historical MFA/Charsiu word onset) - 0.12 s; waveform is truncated to
int(cutoff*16000) samples BEFORE the stage① HuBERT call, so no post-cutoff waveform enters extraction.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

CK_SHA = '6e28569ccebe38bec07dcf19c82aa938bb904f9e252b933038cdef68659e45dd'
PAIR_PROTOCOL_SHA = 'b00dcc6974b8ed0ffcefe6c22901f767c023b3b5c6d736724420917548280065'
CROP_MARGIN_S = 0.12
PAIRS = ((1, '情侣', '同学'), (3, '白天', '晚上'), (4, '声音', '动静'), (9, '八月', '九月'))


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='project root containing 实验/...')
    parser.add_argument('--out', type=Path, required=True, help='isolated experiment directory for results')
    return parser.parse_args()


def main(args):
    ROOT = args.root.resolve()
    EXP = ROOT / '实验'
    HERE = args.out.resolve()
    OLD = EXP / '第二步文字接续-PoBen5'
    RUN = EXP / '旧二扩量-14MK2H'
    WORD_RUN = EXP / '旧二换词-SeQPdc'
    ALIGN = EXP / '细标时对照-TnFFoA'
    CK = RUN / 'snapshots/text-38400.pt'
    sys.path.insert(0, str(OLD))
    os.umask(0o077)
    for var in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ.setdefault(var, '1')
    sys.dont_write_bytecode = True

    import run_text as r
    import compare as c

    T = r.torch
    require = r.require
    sha = r.tp.sha256_file
    save_json = r.tp.atomic_json
    CONTRACT = r.old.CONTRACT

    def read(path):
        return json.loads(Path(path).read_bytes())

    def mean_abs(x):
        return float(x.abs().mean())

    def causal(n):
        x = T.arange(n)
        return x[None, :] > x[:, None]

    def make_history(model, ids, prefix, n):
        """Deterministic autoregressive suffix after a shared real prefix; stop ignored (diagnostic)."""
        memory, padding = model._encode(ids, T.tensor([ids.shape[1]]))
        history = prefix.new_zeros(1, n + 1, model.config.acoustic_dim)
        k = prefix.shape[1]
        history[0, 1:k + 1] = prefix[0]
        mask = causal(n)
        stops = []
        for j in range(k, n):
            hidden = model._decode(history[:, :j + 1], memory, padding, mask[:j + 1, :j + 1])[:, -1]
            stops.append(float(T.sigmoid(model.stop_output(hidden)[0, 0])))
            history[:, j + 1] = model.frame_output(hidden)
        return history[:, 1:], stops

    def forward_two(model, ids_a, ids_b, history, n):
        """Teacher-forced model.forward on ONE shared generated history for texts A and B -> (2,n,768)."""
        length = T.tensor([n])
        a = model(ids_a, T.tensor([ids_a.shape[1]]), history, length).prediction
        bb = model(ids_b, T.tensor([ids_b.shape[1]]), history, length).prediction
        return T.cat((a, bb), dim=0)

    def stats(a, b, mask, outside_mask, scale):
        diff = (a - b).abs().mean(dim=-1)
        if diff.ndim == 2:
            require(diff.shape[0] == 1, 'stats expects single-row tensors')
            diff = diff[0]
        main = float(diff[mask].mean())
        outside = float(diff[outside_mask].mean())
        return {'word_mae': main, 'outside_mae': outside,
                'word_over_outside': main / max(outside, 1e-12),
                'word_over_real_adjacent': main / max(scale, 1e-12)}

    require(os.environ.get('CUDA_VISIBLE_DEVICES') in ('', None), 'CPU-only runtime required')
    require(T.version.cuda is None and not T.cuda.is_available(), 'CPU-only torch required')
    T.set_num_threads(6)
    T.set_num_interop_threads(1)
    require(sha(CK) == CK_SHA, 'wrong checkpoint')
    require(sha(WORD_RUN / 'protocol.json') == PAIR_PROTOCOL_SHA, 'pairs protocol changed')
    old_protocol = read(WORD_RUN / 'protocol.json')
    require(old_protocol['checkpoint_sha256'] == CK_SHA, 'pairs protocol checkpoint mismatch')
    old_plans = {p['id']: p for p in old_protocol['pairs']}
    for name, value in old_protocol['fixed_inputs'].items():
        require(sha(ALIGN / name) == value, f'timing input changed: {name}')
    spec = read(RUN / 'protocol.json')
    require(sha(OLD / 'run_text.py') == spec['original_trainer_sha256'], 'old inference code changed')
    dev = r.manifest(r.old.DEV)
    original_run = read(RUN / 'step-38400/generation.json')
    require(CK_SHA == original_run['checkpoint_sha256'], 'wrong archived audio')

    model, vocab = r.reload(CK)
    model.requires_grad_(False)
    hub = r.load_hub()
    decoder, voc = r.load_voc_and_decoder()
    source_hashes = {
        'checkpoint': sha(CK),
        'script': sha(Path(__file__)),
        'run_text': sha(OLD / 'run_text.py'),
        'pairs_protocol': sha(WORD_RUN / 'protocol.json'),
        'pairs_script': sha(WORD_RUN / 'diagnose_words.py'),
        'dev': sha(r.old.DEV),
        'mel_checkpoint': sha(r.old.MEL_CKPT),
        'mfa': sha(ALIGN / 'mfa-raw.json'),
        'charsiu': sha(ALIGN / 'charsiu-raw.json'),
        'fixed_cases': sha(ALIGN / 'fixed/cases.json'),
    }
    HERE.mkdir(parents=True, exist_ok=True)
    for sub in ('audio', 'tensors', 'score-input'):
        (HERE / sub).mkdir(exist_ok=True)
    save_json(HERE / 'protocol.json', {
        'checkpoint_sha256': CK_SHA,
        'script_sha256': sha(Path(__file__)),
        'source_hashes': source_hashes,
        'crop_rule': 'cutoff = earliest onset over historical MFA+Charsiu starts minus 0.12 s; waveform truncated to int(cutoff*16000) BEFORE stage1',
        'cutoff_margin_seconds': CROP_MARGIN_S,
        'contract': CONTRACT,
        'borrowed_real': True,
        'checkpoint_updates': 0,
        'receptive_field_note': 'Convolutional frontend RF of every cropped frame ends before crop end; because the waveform itself is truncated, HuBERT transformer self-attention never sees a post-cutoff sample. Not proof that invisible context has no effect.',
        'arms': {
            'cropped_real_prefix_A': 'waveform cropped before stage1; identical cropped real prefix and same n for A/B; deterministic autoregressive suffix, stop ignored; diagnostic',
            'cropped_real_prefix_B': 'same cropped real prefix as A, replacement text; no original future acoustic values',
            'cropped_full_encoded_prefix_A': 'CONFOUNDED: full waveform through stage1, then truncated at same frame grid; isolates full-utterance HuBERT normalisation/context vs true crop; NOT a clean prefix',
            'cropped_full_encoded_prefix_B': 'CONFOUNDED: same encoded context, replacement text',
            'real_teacher_A': 'LABELED HISTORICAL/FULL TEACHER DIAGNOSTIC: original full HuBERT features, original text, model.forward; no audio',
            'real_teacher_B': 'LABELED HISTORICAL/FULL TEACHER DIAGNOSTIC: original full HuBERT features, replacement text; no audio',
            'anchor_A': 'model.forward on A-generated post-prefix history for both texts; isolates text response without original future frames',
            'anchor_B': 'model.forward on B-generated post-prefix history for both texts',
            'original_full_real_control': 'untouched original full real feature to same stage3; borrowed-real positive control',
        },
        'asr': 'fixed Qwen VerifiedASR CPU, 6 torch threads; private raw transcripts stored separately',
    })
    outcomes, private = [], []

    def score_tracks(pair_id, audio, words, prompts):
        paths = []
        for name, meta in audio.items():
            wav = c.read_mono(meta['path'], 16000)
            require(len(wav) > 0 and abs(len(wav) / 16000 - meta['seconds']) < .0002, 'score read length differs')
            path = HERE / 'score-input' / f'{pair_id}-{name}.wav'
            r.sf.write(path, c.loudness_match(wav), 16000, subtype='PCM_16')
            paths.append(path)
        raw = asr.transcribe(paths)
        result = {}
        for track, item in zip(audio, raw, strict=True):
            require(item['error'] is None and isinstance(item['text'], str), 'ASR scoring failed')
            norm = c.normalize_text(item['text'])
            index = 1 if '_B' in track else 0
            wanted, other = c.normalize_text(words[index]), c.normalize_text(words[1 - index])
            result[track] = {**c.edit_counts(c.normalize_text(prompts[index]), norm),
                             'target_present': wanted in norm, 'other_present': other in norm,
                             'target_only': wanted in norm and other not in norm,
                             'recognized_characters': len(norm)}
        return result, dict(zip(audio, raw, strict=True))

    try:
        for case, a_word, b_word in PAIRS:
            pair_id = f'{case:04d}'
            plan = old_plans[pair_id]
            row = dev[case - 1]
            current = row['text']
            require(current.count(a_word) == 1 and b_word not in current and len(a_word) == len(b_word), 'bad word pair')
            prompts = (current, current.replace(a_word, b_word))
            ids = [T.tensor([vocab.encode(v)]) for v in prompts]
            require(ids[0].shape == ids[1].shape and all(r.UNK_ID not in z.tolist()[0] for z in ids), 'text encoding mismatch')
            target = r.encode(hub, row, development=True).unsqueeze(0)
            n = target.shape[1]
            cutoff = min(plan['timing_starts']) - CROP_MARGIN_S
            require(cutoff > 0, 'cutoff must be positive')
            crop_samples = int(cutoff * CONTRACT['sample_rate'])
            require(crop_samples > CONTRACT['receptive_field'], 'crop shorter than receptive field')
            full_wave = r.load_clean_waveforms(Path(row['audio']))[0]
            cropped_wave = full_wave[:crop_samples].contiguous()
            with T.no_grad():
                cropped_feats, cropped_lens = hub(cropped_wave.unsqueeze(0), T.tensor([cropped_wave.numel()]))
            k_frames = int(cropped_lens.item())
            expected_k = 1 + (crop_samples - CONTRACT['receptive_field']) // CONTRACT['stride']
            require(k_frames == expected_k, f'cropped frame count {k_frames} != expected {expected_k}')
            crop_prefix = cropped_feats[0, :k_frames].contiguous().unsqueeze(0)
            require(crop_prefix.shape[2] == CONTRACT['dim'], 'wrong feature dim')
            # exact receptive-field end vs actual crop duration (conv frontend only)
            rf_end_seconds = ((k_frames - 1) * CONTRACT['stride'] + CONTRACT['receptive_field']) / CONTRACT['sample_rate']
            crop_duration = crop_samples / CONTRACT['sample_rate']
            require(rf_end_seconds <= crop_duration + 1e-9, 'receptive field crosses crop end')
            # A/B identical cropped real prefix, identical total n
            roll_a, stop_a = make_history(model, ids[0], crop_prefix, n)
            roll_b, stop_b = make_history(model, ids[1], crop_prefix, n)
            require(T.allclose(roll_a[:, :k_frames], crop_prefix, atol=0, rtol=0), 'A prefix drifted')
            require(T.allclose(roll_b[:, :k_frames], crop_prefix, atol=0, rtol=0), 'B prefix drifted')
            require(roll_a.shape == roll_b.shape == target.shape, 'A/B n mismatch')
            # CONFOUNDED arm: full waveform through stage1, truncated at same frame grid
            full_enc = target[:, :k_frames, :].contiguous()
            conf_a, stop_ca = make_history(model, ids[0], full_enc, n)
            conf_b, stop_cb = make_history(model, ids[1], full_enc, n)
            # anchors: identical post-prefix generated histories, no original future frames
            shared_a = forward_two(model, ids[0], ids[1], roll_a, n)
            shared_b = forward_two(model, ids[0], ids[1], roll_b, n)
            teacher_a = model(ids[0], T.tensor([ids[0].shape[1]]), target, T.tensor([n])).prediction
            teacher_b = model(ids[1], T.tensor([ids[1].shape[1]]), target, T.tensor([n])).prediction
            # word window on the original frame grid
            times = CONTRACT['first_frame_seconds'] + T.arange(n) * CONTRACT['frame_step_seconds']
            start, end = plan['seconds_intersection']
            word = (times >= start) & (times < end)
            elsewhere = (times < start - .12) | (times >= end + .12)
            wide = (times >= start - .10) & (times < end + .10)
            require(int(word.sum()) >= 6 and int(elsewhere.sum()) >= 10, 'insufficient word/outside frames')
            scale = mean_abs((target[0, 1:] - target[0, :-1])[word[1:]])
            prefix_frames = T.arange(n) < k_frames
            shared_prefix_ok = bool(T.equal(roll_a[:, :k_frames], crop_prefix) and T.equal(roll_b[:, :k_frames], crop_prefix))
            same_shape_ok = bool(roll_a.shape == roll_b.shape == target.shape)
            feat_checks = {
                'n': n, 'k_frames': k_frames, 'crop_samples': crop_samples,
                'cutoff_seconds': cutoff, 'crop_duration_seconds': crop_duration,
                'last_cropped_frame_rf_end_seconds': float(rf_end_seconds),
                'all_rf_end_before_cutoff': bool(rf_end_seconds <= crop_duration + 1e-9),
                'cropped_vs_full_prefix_mae': mean_abs(crop_prefix - full_enc),
                'cropped_prefix_equals_full_prefix': bool(T.equal(crop_prefix, full_enc)),
                'word_frames': int(word.sum()), 'outside_frames': int(elsewhere.sum()),
                'real_adjacent_word_mae': scale,
                'shared_prefix_identical_A_B': shared_prefix_ok,
                'same_shape_A_B_target': same_shape_ok,
                'cropped_suffix_word_mae': stats(roll_a, roll_b, word, elsewhere, scale),
                'full_encoded_prefix_word_mae': stats(conf_a, conf_b, word, elsewhere, scale),
                'anchor_A_word_mae': stats(shared_a[0:1], shared_a[1:2], word, elsewhere, scale),
                'anchor_B_word_mae': stats(shared_b[0:1], shared_b[1:2], word, elsewhere, scale),
                'full_real_teacher_diagnostic_word_mae': stats(teacher_a, teacher_b, word, elsewhere, scale),
                'wide_word_mae_cropped': mean_abs((roll_a[0] - roll_b[0])[wide]),
                'stop_signals': {
                    'cropped_A': {'first': stop_a[0], 'last': stop_a[-1], 'max': max(stop_a), 'min': min(stop_a)},
                    'cropped_B': {'first': stop_b[0], 'last': stop_b[-1], 'max': max(stop_b), 'min': min(stop_b)},
                    'full_encoded_A': {'first': stop_ca[0], 'last': stop_ca[-1], 'max': max(stop_ca), 'min': min(stop_ca)},
                    'full_encoded_B': {'first': stop_cb[0], 'last': stop_cb[-1], 'max': max(stop_cb), 'min': min(stop_cb)},
                },
                'stop_ignored_diagnostic': True,
            }
            tensors = {
                'target': target[0].contiguous(),
                'cropped': crop_prefix[0].contiguous(),
                'ids': T.cat(ids, dim=0).contiguous(),
                'rollout': T.cat((roll_a, roll_b), dim=0).contiguous(),
                'full_encoded_prefix': full_enc[0].contiguous(),
                'full_encoded_rollout': T.cat((conf_a, conf_b), dim=0).contiguous(),
                'shared_A': shared_a.contiguous(),
                'shared_B': shared_b.contiguous(),
                'full_real_teacher_A_diagnostic': teacher_a[0].contiguous(),
                'full_real_teacher_B_diagnostic': teacher_b[0].contiguous(),
                'cropped_waveform': cropped_wave.float().contiguous(),
                'frame_times': times.float(),
            }
            torch_path = HERE / 'tensors' / f'{pair_id}.pt'
            T.save({name: value.cpu() for name, value in tensors.items()}, torch_path)
            audio = {'real_control': r.render(decoder, voc, target, n, HERE / 'audio' / f'{pair_id}-real-control.wav')}
            require(audio['real_control']['sha256'] == original_run['rows'][case - 1]['tracks']['real_features']['sha256'],
                    'real control not same as historical')
            for name, feats in (('text_A', roll_a), ('text_B', roll_b),
                                ('full_encoded_text_A', conf_a), ('full_encoded_text_B', conf_b)):
                audio[name] = r.render(decoder, voc, feats, n, HERE / 'audio' / f'{pair_id}-{name}.wav') | {
                    'frames': n}
            prefix_wav = HERE / 'audio' / f'{pair_id}-prefix-only.wav'
            audio['prefix_only'] = r.render(decoder, voc, crop_prefix, k_frames, prefix_wav) | {
                'machine_only': True, 'note': 'prefix-only diagnostic; expected to omit target word; not boundary proof'}
            outcomes.append({'id': pair_id, 'scene': plan['scene'], 'words': [a_word, b_word],
                             'prompts': prompts, 'token_ids': [z.tolist()[0] for z in ids],
                             'changed_tokens': plan['changed_tokens'],
                             'seconds_intersection': [start, end], 'timing_starts': plan['timing_starts'],
                             'timing_ends': plan['timing_ends'],
                             'feature_checks': feat_checks,
                             'tensor_path': str(torch_path), 'tensor_sha256': sha(torch_path),
                             'audio': audio, 'audio_sha256': {k: v['sha256'] for k, v in audio.items()}})
            print(f'ROLLED {pair_id}', flush=True)
    finally:
        hub.close()

    asr = c.VerifiedASR(repo=c.find_repo(ROOT, None), model_dir=ROOT / '模型/ASR-project-verified-001',
                        device='cpu', dtype='float32', batch_size=2, max_new_tokens=256, language='Chinese')
    asr.load()
    for pair, row in zip(PAIRS, outcomes, strict=True):
        row['score'], raw = score_tracks(f'{pair[0]:04d}', row['audio'], [pair[1], pair[2]], row['prompts'])
        private.append({'id': row['id'], 'tracks': raw})
        print(f'SCORED {row["id"]}', flush=True)
    save_json(HERE / 'transcripts-private.json', private)
    save_json(HERE / 'summary.json', {
        'status': 'completed', 'checkpoint_sha256': CK_SHA,
        'pairs': [{'id': x['id'], 'words': x['words'], 'feature_checks': x['feature_checks'],
                   'score': x['score'], 'audio_sha256': x['audio_sha256'], 'tensor_sha256': x['tensor_sha256']}
                  for x in outcomes],
        'counts': {
            'real_control_target_only': sum(x['score']['real_control']['target_only'] for x in outcomes),
            'cropped_A_target_only': sum(x['score']['text_A']['target_only'] for x in outcomes),
            'cropped_B_target_only': sum(x['score']['text_B']['target_only'] for x in outcomes),
            'full_encoded_A_target_only': sum(x['score']['full_encoded_text_A']['target_only'] for x in outcomes),
            'full_encoded_B_target_only': sum(x['score']['full_encoded_text_B']['target_only'] for x in outcomes),
            'prefix_only_target_or_other': sum(1 for x in outcomes if x['score']['prefix_only']['target_present'] or x['score']['prefix_only']['other_present']),
        },
        'same_n_k_A_B': all(x['feature_checks']['shared_prefix_identical_A_B'] and x['feature_checks']['same_shape_A_B_target'] for x in outcomes),
        'prefix_only_machine_only': 'prefix-only tracks are machine-only; absence of target word is not boundary proof',
    })
    print('CROP DIAGNOSIS COMPLETE', flush=True)


if __name__ == '__main__':
    args = parse()
    root = args.root.resolve()
    out_arg = args.out.resolve()
    if root != Path('/data/wsl/语音信息合成'):
        raise ValueError('strict pinned project root required')
    if out_arg.parent != root / '实验/截断前序追因-001':
        raise ValueError('out must be a child of the isolated crop experiment dir')
    out_arg.mkdir(parents=True, exist_ok=False, mode=0o700)
    start = time.monotonic()
    receipt = {'status': 'failed', 'checkpoint_updates': 0}
    try:
        main(args)
        receipt['status'] = 'completed'
    except BaseException as exc:
        receipt['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        receipt['seconds'] = time.monotonic() - start
        (out_arg / 'exit.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
