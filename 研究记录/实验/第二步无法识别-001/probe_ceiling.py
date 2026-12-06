"""Ceiling of a token-only lookup on the fixed 160-clip training cache."""
from collections import defaultdict
import json
import sys
from pathlib import Path
import torch
from common import c, context, private_dir, read_json, write_json


def blocks(x, counts):
    return x.split(counts, dim=0)


def main(work):
    work = Path(work).resolve(strict=True)
    cfg, vocab, model = context()
    sums = defaultdict(lambda: torch.zeros(768, dtype=torch.float64))
    counts = defaultdict(int)
    for ids, feats in cfg['rows']:
        target = (feats.float()-model.center)/model.scale
        ids = ids.long()
        h, proto, _ = model.encode(ids[None], torch.tensor([len(ids)]))
        sizes = model.align(proto, target[None], torch.tensor([len(ids)]),
                            torch.tensor([len(target)]))[0].tolist()
        for token, block in zip(ids.tolist(), blocks(target, sizes), strict=True):
            sums[token] += block.sum(0).double()
            counts[token] += block.size(1)
    means = {k: sums[k]/counts[k] for k in sums}
    total = {'mse': 0.0, 'abs': 0.0, 'n': 0, 'cos': 0.0, 'pred_sq': 0.0,
             'target_sq': 0.0, 'target_sum': 0.0}
    for ids, feats in cfg['rows']:
        target = (feats.float()-model.center)/model.scale
        ids = ids.long()
        h, proto, _ = model.encode(ids[None], torch.tensor([len(ids)]))
        sizes = model.align(proto, target[None], torch.tensor([len(ids)]),
                            torch.tensor([len(target)]))[0].tolist()
        pred = torch.cat([means[t].float().expand(block.size(0), 768) for t, block in
                          zip(ids.tolist(), blocks(target, sizes), strict=True)], dim=0)
        assert pred.shape == target.shape
        total['mse'] += float((pred-target).square().sum())
        total['abs'] += float((pred-target).abs().sum())
        total['n'] += target.numel()
        total['pred_sq'] += float(pred.square().sum())
        total['target_sq'] += float(target.square().sum())
        total['target_sum'] += float(target.sum())
        total['cos'] += sum(float((pred[t]@target[t])/(pred[t].norm()*target[t].norm()+1e-12))
                            for t in range(target.size(0)))
    frames = sum(len(f) for _, f in cfg['rows'])
    variance = total['target_sq']-total['target_sum']**2/total['n']
    report = {'status': 'completed', 'clips': len(cfg['rows']),
              'r2': 1-total['mse']/variance,
              'l1': total['abs']/total['n'],
              'predicted_rms': (total['pred_sq']/total['n'])**0.5,
              'target_rms': (total['target_sq']/total['n'])**0.5,
              'frame_cosine': total['cos']/frames,
              'tokens': len(means)}
    write_json(work/'ceiling.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
