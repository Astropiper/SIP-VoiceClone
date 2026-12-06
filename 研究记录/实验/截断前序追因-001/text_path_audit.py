"""Frozen text-path geometry/attention diagnostic; never train or mutate weights."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

CK_SHA = '6e28569ccebe38bec07dcf19c82aa938bb904f9e252b933038cdef68659e45dd'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if root != Path('/data/wsl/语音信息合成'):
        raise ValueError('The existing inference helpers require the pinned private root')
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.umask(0o077)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for name in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ[name] = '1'
    sys.path.insert(0, str(root / '实验/第二步文字接续-PoBen5'))
    import run_text as r
    t = r.torch
    if t.version.cuda is not None:
        raise ValueError('CPU-only runtime required')
    t.set_num_threads(6)
    t.set_num_interop_threads(1)
    ck = root / '实验/旧二扩量-14MK2H/snapshots/text-38400.pt'
    r.require(r.tp.sha256_file(ck) == CK_SHA, 'Wrong frozen checkpoint')
    source = root / '实验/旧二换词-SeQPdc/protocol.json'
    plans = json.loads(source.read_bytes())['pairs']
    model, vocab = r.reload(ck)
    model.requires_grad_(False)
    dev = r.manifest(r.old.DEV)
    started = time.monotonic()
    receipt = {'status': 'failed', 'checkpoint_updates': 0}
    r.tp.atomic_json(out / 'protocol.json', {
        'checkpoint_sha256': CK_SHA, 'script_sha256': r.tp.sha256_file(Path(__file__)),
        'text_source_sha256': r.tp.sha256_file(root / '程序/SIP-VoiceClone/tts/text.py'),
        'word_protocol_sha256': r.tp.sha256_file(source), 'threads': 6,
        'diagnostic': 'teacher history from full encoded real recording; not clean prefix or pure text',
        'decision': 'trace where distinct text positions/pairs lose distinction; attention is descriptive, not proof of pronunciation',
        'checkpoint_updates': 0,
    })

    def geometry(value):
        result = []
        for seq in value:
            norm = seq.norm(dim=-1)
            cos = t.nn.functional.normalize(seq, dim=-1) @ t.nn.functional.normalize(seq, dim=-1).T
            keep = ~t.eye(len(seq), dtype=t.bool)
            result.append({'offdiag_cosine_mean': float(cos[keep].mean()),
                           'offdiag_cosine_min': float(cos[keep].min()),
                           'position_centered_rms': float((seq - seq.mean(0)).square().mean().sqrt()),
                           'norm_mean': float(norm.mean())})
        return {'branches': result, 'pair_mae': float((value[0] - value[1]).abs().mean())}

    rows, saved = [], {}
    hub = r.load_hub()
    try:
        with t.inference_mode():
            for plan in plans:
                key = plan['id']
                target = r.encode(hub, dev[int(key) - 1], development=True).unsqueeze(0)
                n = target.shape[1]
                tokens = t.tensor(plan['token_ids'])
                sizes = t.tensor([tokens.shape[1]] * 2)
                lengths = t.tensor([n] * 2)
                geometry_trace, attention = {}, {}
                handles = []
                default = model(tokens, sizes, target.expand(2, -1, -1), lengths).prediction
                embeddings = model.token_embedding(tokens)
                geometry_trace['embedding'] = geometry(embeddings)
                for index, layer in enumerate(model.encoder.layers):
                    def capture_encoder(module, inputs, output, index=index):
                        geometry_trace[f'encoder_layer_{index}'] = geometry(output)
                    handles.append(layer.register_forward_hook(capture_encoder))
                def capture_final(module, inputs, output):
                    geometry_trace['encoder_final'] = geometry(output)
                handles.append(model.encoder.norm.register_forward_hook(capture_final))
                for index, layer in enumerate(model.decoder.layers):
                    def request_weights(module, inputs, kwargs):
                        kwargs = dict(kwargs, need_weights=True, average_attn_weights=False)
                        return inputs, kwargs
                    def capture_attention(module, inputs, output, index=index):
                        attention[index] = {'weights': output[1].detach(), 'output': output[0].detach()}
                    handles.append(layer.multihead_attn.register_forward_pre_hook(request_weights, with_kwargs=True))
                    handles.append(layer.multihead_attn.register_forward_hook(capture_attention))
                try:
                    instrumented = model(tokens, sizes, target.expand(2, -1, -1), lengths).prediction
                finally:
                    for handle in handles:
                        handle.remove()
                max_delta = float((default - instrumented).abs().max())
                t.testing.assert_close(default, instrumented, atol=2e-5, rtol=2e-5)
                times = r.old.CONTRACT['first_frame_seconds'] + t.arange(n) * r.old.CONTRACT['frame_step_seconds']
                start, end = plan['seconds_intersection']
                word = (times >= start) & (times < end)
                changed = t.tensor(plan['changed_tokens'])
                layer_metrics = {}
                for index, captured in attention.items():
                    weights = captured['weights']
                    # Shape: branch, head, acoustic position, text position.
                    entropy = -(weights.clamp_min(1e-30).log() * weights).sum(-1) / math.log(tokens.shape[1])
                    changed_mass = weights[..., changed].sum(-1)
                    layer_metrics[str(index)] = {
                        'entropy_ratio_mean': float(entropy.mean()),
                        'changed_token_mass_word_by_head': changed_mass[:, :, word].mean(-1).tolist(),
                        'changed_token_mass_outside_by_head': changed_mass[:, :, ~word].mean(-1).tolist(),
                        'uniform_changed_token_mass': len(changed) / tokens.shape[1],
                        'time_total_variation_mean': float((weights[:, :, 1:] - weights[:, :, :-1]).abs().sum(-1).mean() / 2),
                        'cross_output_pair_mae': float((captured['output'][0] - captured['output'][1]).abs().mean()),
                        'cross_output_position_centered_rms': float((captured['output'] - captured['output'].mean(1, keepdim=True)).square().mean().sqrt()),
                        'cross_output_rms': float(captured['output'].square().mean().sqrt()),
                    }
                rows.append({'id': key, 'scene': plan['scene'], 'frames': n,
                             'text_geometry': geometry_trace, 'attention': layer_metrics,
                             'instrumentation_max_abs_delta': max_delta,
                             'prediction_pair_word_mae': float((default[0, word] - default[1, word]).abs().mean())})
                saved[key] = {'attention': attention, 'default': default, 'target': target, 'tokens': tokens}
                print(f'AUDITED {key}', flush=True)
        r.tp.atomic_torch_save(out / 'tensors.pt', saved)
        r.tp.atomic_json(out / 'summary.json', {'status': 'completed', 'rows': rows, 'checkpoint_updates': 0})
        r.require(r.tp.sha256_file(ck) == CK_SHA, 'Frozen checkpoint changed')
        receipt['status'] = 'completed'
    except BaseException as error:
        receipt['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        hub.close()
        receipt['seconds'] = time.monotonic() - started
        r.tp.atomic_json(out / 'exit.json', receipt)


if __name__ == '__main__':
    main()
