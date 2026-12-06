"""Read-only probe: where the predicted features lose the words."""
import argparse
from collections import defaultdict
from pathlib import Path

from common import (PILOT, ROOT, at_counts, c, context, frame_counts, predict,
                    previous, private_dir, read_json, torch, write_json)
from run_trial import model_for

EXPANDED = ROOT/'实验/字音扩量-task21-ncZLmW'
CACHE_SHA = '768589e5bade621810fba5dc20eed7de576ba9cf1ecfd75ecc03efac7148df57'
CHECKPOINTS = {'1200': PILOT/'new/text-1200.pt',
               '10000': EXPANDED/'text-10000.pt'}


def load_models():
    small_cfg, small_vocab, small = context()
    assert c.file_sha256(PILOT/'new/text-1200.pt') == 'fdc8edb5aa309aeeb1d461154a5eb61ace67ec730397c6011a26d3d848d948ee'
    path = EXPANDED/'targets.pt'
    assert c.file_sha256(path) == CACHE_SHA
    big = torch.load(path, map_location='cpu', weights_only=True)
    big_vocab = previous.TextVocabulary(big['vocab'])
    assert big['vocab'][:len(small_vocab)] == small_vocab.tokens
    big_model = model_for('new', big, big_vocab).eval()
    saved = torch.load(EXPANDED/'text-10000.pt', map_location='cpu', weights_only=True)
    assert saved['step'] == 10000 and saved['cache_sha256'] == CACHE_SHA
    big_model.load_state_dict(saved['state'], strict=True)
    return {'1200': (small_cfg, small_vocab, small),
            '10000': (big, big_vocab, big_model)}


def blocks(values, counts):
    return values.double().split(counts, dim=1)


def summarize(values, counts):
    pieces = blocks(values, counts)
    means = torch.cat([p.mean(1, keepdim=True) for p in pieces], dim=1)
    residual = torch.cat([p - p.mean(1, keepdim=True) for p in pieces], dim=1)
    return means, residual, pieces


def cosine(a, b):
    a = a.flatten().double(); b = b.flatten().double()
    denom = a.norm()*b.norm()
    return float((a@b)/denom) if float(denom) > 1e-12 else None


def grid(residual, width=8):
    # One scalar per frame (RMS over dimensions), resampled to a fixed width.
    x = residual.square().mean(-1).sqrt().flatten().double()
    if x.numel() < 2:
        return x.repeat(width)
    index = torch.linspace(0, x.numel()-1, width)
    low = index.floor().long().clamp(0, x.numel()-1)
    high = index.ceil().long().clamp(0, x.numel()-1)
    weight = index-low
    return x[low]*(1-weight)+x[high]*weight


def analyse(name, cfg, vocab, model, dev_rows, dev_targets):
    per_sentence = []
    token_patterns = defaultdict(list)
    skipped = []
    for i, row in enumerate(dev_rows):
        ids_list = vocab.encode(row['text'])
        if previous.UNK_ID in ids_list:
            skipped.append(row['id'])
            continue
        real = dev_targets[i].float().unsqueeze(0)
        y, n, meta = predict(model, 'new', row['text'], vocab)
        assert not meta['hit_limit']
        counts = frame_counts(meta['predicted_durations'], real.size(1))
        ids = torch.tensor([ids_list])
        h, proto, _ = model.encode(ids, torch.tensor([ids.shape[1]]))
        pred = at_counts(model, h, proto, counts)
        assert pred.shape == real.shape
        pm, pr, pp = summarize(pred, counts)
        rm, rr, rp = summarize(real, counts)
        target = (real-model.center)/model.scale
        counts_t = torch.tensor(counts, dtype=torch.long)
        own_ids = torch.searchsorted(counts_t.cumsum(0).contiguous(),
                                     torch.arange(real.size(1))[None,:].contiguous(),
                                     right=True).clamp(max=len(counts)-1)
        own = proto.gather(1, own_ids.unsqueeze(-1).expand(-1,-1,proto.size(-1)))
        means_cos = [cosine(a, b) for a, b in zip(pp, rp, strict=True)]
        residual_cos = [cosine(a-a.mean(1, keepdim=True), b-b.mean(1, keepdim=True))
                        for a, b in zip(pp, rp, strict=True)]
        p_rms = float(pr.square().mean().sqrt()); r_rms = float(rr.square().mean().sqrt())
        block_mean = torch.cat([p.mean(1, keepdim=True).expand_as(p) for p in pp], dim=1)
        pred_norm = (pred-model.center)/model.scale
        frame_cos = [cosine(pred_norm[0, t], target[0, t]) for t in range(target.size(1))]
        mse = float((pred_norm-target).square().mean())
        variance = float(target.var(unbiased=False))
        per_sentence.append({'id': row['id'], 'chars': len(c.normalize_text(row['text'])),
                             'frames': int(real.size(1)), 'tokens': len(counts),
                             'mean_cosine': sum(x for x in means_cos if x is not None)/max(1, sum(x is not None for x in means_cos)),
                             'residual_cosine': sum(x for x in residual_cos if x is not None)/max(1, sum(x is not None for x in residual_cos)),
                             'frame_cosine': sum(x for x in frame_cos if x is not None)/max(1, sum(x is not None for x in frame_cos)),
                             'predicted_residual_rms': p_rms, 'real_residual_rms': r_rms,
                             'residual_ratio': p_rms/r_rms if r_rms else None,
                             'one_frame_units': sum(x == 1 for x in counts),
                             'predicted_norm_rms': float(pred_norm.square().mean().sqrt()),
                             'target_norm_rms': float(target.square().mean().sqrt()),
                             'r2': 1-mse/variance if variance else None,
                             'l1_prediction': float((pred-target).abs().mean()),
                             'l1_block_mean': float((block_mean-target).abs().mean()),
                             'l1_prototype': float((own-target).abs().mean()),
                             'l1_zero': float(target.abs().mean())})
        for token, a, b in zip(ids[0].tolist(), pp, rp, strict=True):
            token_patterns[token].append((grid(a-a.mean(1, keepdim=True)), grid(b-b.mean(1, keepdim=True))))
    assert per_sentence
    repeated = {}
    for token, pairs in token_patterns.items():
        if len(pairs) < 2:
            continue
        def average_pairwise(kind):
            vals = []
            for i in range(len(pairs)):
                for j in range(i+1, len(pairs)):
                    vals.append(cosine(pairs[i][kind], pairs[j][kind]))
            return sum(x for x in vals if x is not None)/max(1, sum(x is not None for x in vals))
        repeated[vocab.tokens[token]] = {'occurrences': len(pairs),
                                         'predicted_pattern_similarity': average_pairwise(0),
                                         'real_pattern_similarity': average_pairwise(1)}
    aggregate = {k: sum(r[k] for r in per_sentence)/len(per_sentence) for k in
                 ('mean_cosine','residual_cosine','frame_cosine','predicted_residual_rms','real_residual_rms',
                  'residual_ratio','predicted_norm_rms','target_norm_rms','r2',
                  'l1_prediction','l1_block_mean','l1_prototype','l1_zero')}
    aggregate['output_weight_norm'] = float(model.output.weight.detach().norm())
    aggregate['prototype_weight_norm'] = float(model.prototype.weight.detach().norm())
    aggregate['sentences'] = len(per_sentence)
    aggregate['skipped_unknown'] = skipped
    aggregate['tokens'] = sum(r['tokens'] for r in per_sentence)
    aggregate['one_frame_fraction'] = sum(r['one_frame_units'] for r in per_sentence)/aggregate['tokens']
    aggregate['repeated_token_types'] = len(repeated)
    aggregate['repeated_mean_predicted_similarity'] = (
        sum(x['predicted_pattern_similarity'] for x in repeated.values())/len(repeated) if repeated else None)
    aggregate['repeated_mean_real_similarity'] = (
        sum(x['real_pattern_similarity'] for x in repeated.values())/len(repeated) if repeated else None)
    return {'checkpoint': name, 'aggregate': aggregate, 'sentences': per_sentence,
            'repeated_tokens': repeated}


def main(work):
    work = private_dir(work)
    models = load_models()
    small_cfg = models['1200'][0]
    dev_rows = read_json(work/'eval-private.json')[:9]
    assert [r['id'] for r in dev_rows] == [f'{i:04}' for i in range(1,10)]
    report = {}
    for name, (cfg, vocab, model) in models.items():
        report[name] = analyse(name, cfg, vocab, model, dev_rows, small_cfg['dev_targets'])
    write_json(work/'probe-fit.json', report)
    print({k: v['aggregate'] for k, v in report.items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    main(p.parse_args().work)
