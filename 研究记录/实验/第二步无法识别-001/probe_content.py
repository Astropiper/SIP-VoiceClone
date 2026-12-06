"""Decompose current predictions into block mean and within-block change."""
import argparse
import json
from pathlib import Path

from common import (PILOT, ROOT, asr_from_pilot, at_counts, c, context, frame_counts,
                    predict, previous, private_dir, read_json, recognize, torch, write_json)
from run_trial import model_for

EXPANDED = ROOT/'实验/字音扩量-task21-ncZLmW'
CACHE_SHA = '768589e5bade621810fba5dc20eed7de576ba9cf1ecfd75ecc03efac7148df57'


def split(values, counts):
    pieces = values.double().split(counts, dim=1)
    mean = torch.cat([p.mean(1, keepdim=True).expand_as(p) for p in pieces], dim=1)
    return mean, values.double()-mean


def main(work):
    work = private_dir(work)
    cfg, vocab, _ = context()
    big = torch.load(EXPANDED/'targets.pt', map_location='cpu', weights_only=True)
    assert c.file_sha256(EXPANDED/'targets.pt') == CACHE_SHA
    words = previous.TextVocabulary(big['vocab'])
    model = model_for('new', big, words).eval()
    saved = torch.load(EXPANDED/'text-10000.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(saved['state'], strict=True)
    rows = read_json(work/'eval-private.json')[:9]
    assert [r['id'] for r in rows] == [f'{i:04}' for i in range(1, 10)]
    dec, voc = previous.load_voc_and_decoder()
    asr, pin = asr_from_pilot()
    audio = work/'content-audio'; audio.mkdir(mode=0o700)
    scores = []; private = []
    for i, row in enumerate(rows):
        real = cfg['dev_targets'][i].float().unsqueeze(0)
        y, n, meta = predict(model, 'new', row['text'], words)
        counts = frame_counts(meta['predicted_durations'], real.size(1))
        ids = torch.tensor([words.encode(row['text'])])
        h, proto, _ = model.encode(ids, torch.tensor([ids.shape[1]]))
        pred = at_counts(model, h, proto, counts)
        pm, pr = split(pred, counts)
        rm, rr = split(real, counts)
        tracks = {'predicted': pred,
                  'real': real,
                  'predicted_mean_real_change': (pm+rr).float(),
                  'real_mean_predicted_change': (rm+pr).float(),
                  'real_mean': rm.float()}
        audio_meta = {k: previous.render(dec, voc, v, v.size(1), audio/f"{row['id']}-{k}.wav")
                      for k, v in tracks.items()}
        torch.set_num_threads(2)
        hyp = dict(zip(tracks, recognize(work, asr, list(audio_meta.values())), strict=True))
        torch.set_num_threads(5)
        ref = c.normalize_text(row['text'])
        scores.append({'id': row['id'], 'chars': len(ref),
                       'edits': {k: c.edit_counts(ref, v)['edit_distance'] for k, v in hyp.items()},
                       'residual_rms': {'predicted': float(pr.square().mean().sqrt()),
                                        'real': float(rr.square().mean().sqrt())}})
        private.append({'id': row['id'], 'reference': row['text'], 'recognitions': hyp})
        print(scores[-1], flush=True)
    totals = {k: sum(s['edits'][k] for s in scores) for k in scores[0]['edits']}
    report = {'status': 'completed', 'checkpoint': c.file_sha256(EXPANDED/'text-10000.pt'),
              'asr': pin, 'cases': scores, 'totals': totals,
              'characters': sum(s['chars'] for s in scores)}
    write_json(work/'content.json', report)
    write_json(work/'content-private.json', private)
    print(totals, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    main(p.parse_args().work)
