"""Check whether the 10k model fits its own training clips."""
from pathlib import Path
import json
from common import ROOT, c, context, previous, torch, write_json
from run_trial import model_for

EXPANDED = ROOT/'实验/字音扩量-task21-ncZLmW'
CACHE_SHA = '768589e5bade621810fba5dc20eed7de576ba9cf1ecfd75ecc03efac7148df57'


def cosine(a, b):
    a = a.flatten().double(); b = b.flatten().double()
    d = a.norm()*b.norm()
    return float(a@b/d) if float(d) > 1e-12 else 0.0


def main(work):
    work = Path(work).resolve(strict=True)
    cfg, vocab, _ = context()
    big = torch.load(EXPANDED/'targets.pt', map_location='cpu', weights_only=True)
    assert c.file_sha256(EXPANDED/'targets.pt') == CACHE_SHA
    words = previous.TextVocabulary(big['vocab'])
    model = model_for('new', big, words).eval()
    saved = torch.load(EXPANDED/'text-10000.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(saved['state'], strict=True)
    rows = []
    for index in (0, 1, 2, 3):
        ids, features = big['rows'][index]
        target = (features.float()-model.center)/model.scale
        tl = torch.tensor([len(ids)])
        h, proto, _ = model.encode(ids[None], tl)
        counts = model.align(proto, target[None], tl, torch.tensor([len(target)]))[0]
        pred, length = model.render_frames(h, proto, counts[None], len(target))
        assert int(length.item()) == len(target)
        own_ids = torch.searchsorted(counts.cumsum(0).contiguous(),
                                     torch.arange(len(target))[None,:].contiguous(),
                                     right=True).clamp(max=len(counts)-1)
        own = proto.gather(1, own_ids.unsqueeze(-1).expand(-1,-1,proto.size(-1)))
        variance = float(target.var(unbiased=False))
        rows.append({'index': index, 'frames': len(target), 'tokens': len(ids),
                     'zero_l1': float(target.abs().mean()),
                     'prediction_l1': float((pred[0]-target).abs().mean()),
                     'prototype_l1': float((own[0]-target).abs().mean()),
                     'r2': 1-float((pred[0]-target).square().mean())/variance,
                     'frame_cosine': sum(cosine(pred[0,t], target[t]) for t in range(len(target)))/len(target),
                     'predicted_rms': float(pred[0].square().mean().sqrt()),
                     'target_rms': float(target.square().mean().sqrt())})
    report = {'checkpoint': c.file_sha256(EXPANDED/'text-10000.pt'), 'rows': rows,
              'mean': {k: sum(r[k] for r in rows)/len(rows) for k in
                       ('zero_l1','prediction_l1','prototype_l1','r2','frame_cosine','predicted_rms','target_rms')}}
    write_json(work/'probe-train.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    import sys
    main(sys.argv[1])
