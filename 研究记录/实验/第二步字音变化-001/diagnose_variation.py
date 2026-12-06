"""Re-run the single-sentence intervention on fixed development and training sets."""
import argparse
from pathlib import Path

from common import (PILOT, SCORES_SHA, asr_from_pilot, at_counts, c, context,
                    frame_counts, predict, previous, private_dir, read_json,
                    recognize, torch, write_json)


def decompose(values, counts):
    blocks = values.double().split(counts, dim=1)
    mean = torch.cat([b.mean(1, keepdim=True).expand_as(b) for b in blocks], dim=1)
    return mean, values.double() - mean


def rms(values):
    return float(values.square().mean().sqrt())


def split_control(predicted, actual, counts, seed):
    pm, pr = decompose(predicted, counts)
    rm, rr = decompose(actual, counts)
    rng = torch.Generator().manual_seed(seed)
    shuffled = []
    for block in rr.split(counts, dim=1):
        n = block.size(1)
        perm = torch.randperm(n, generator=rng)
        if n > 1 and torch.equal(perm, torch.arange(n)):
            perm = perm.roll(1)
        shuffled.append(block[:, perm])
    p_norm, r_norm = rms(pr), rms(rr)
    changed = {
        'real_change': (pm + rr).float(),
        'real_mean': (rm + pr).float(),
        'gain': (pm + pr * (r_norm / p_norm if p_norm > 1e-12 else 1)).float(),
        'shuffled': (pm + torch.cat(shuffled, dim=1)).float(),
    }
    return changed, {'predicted_rms': p_norm, 'real_rms': r_norm,
                     'gain_matched': p_norm > 1e-12 or r_norm <= 1e-12}


def concentration(counts, ids, vocab):
    pause = [vocab.tokens[i] in ',.!?;:\' -' or vocab.tokens[i] == '<space>' for i in ids]
    spoken = [n for n, is_pause in zip(counts, pause, strict=True) if not is_pause]
    pauses = [n for n, is_pause in zip(counts, pause, strict=True) if is_pause]
    return {'whole_frames': sum(counts), 'longest': max(counts),
            'longest_spoken': max(spoken, default=0), 'longest_pause': max(pauses, default=0),
            'one_frame_units': counts.count(1), 'units': len(counts),
            'spoken_one_frame_units': spoken.count(1), 'spoken_units': len(spoken)}


@torch.inference_mode()
def main(out):
    out = private_dir(out)
    # Historical renders use six intra-op threads; exact PCM replay depends on it.
    cfg, vocab, net = context(6)
    archived = read_json(PILOT / 'new/generation.json')
    assert c.file_sha256(PILOT / 'scores.json') == SCORES_SHA
    historical = read_json(PILOT / 'scores.json')
    assert archived['sha256'] == historical['checkpoints']['new']
    assert historical['status'] == 'completed' and historical['asr']['errors'] == 0
    dev = []
    for i, row in enumerate(archived['rows'][:9]):
        assert row['id'] == f'{i+1:04}' and row['kind'] == 'dev'
        if previous.UNK_ID not in vocab.encode(row['text']):
            dev.append((row['id'], row['scene'], row['text'], cfg['dev_targets'][i], row['tracks']))
    selected = (PILOT / 'selection-final.jsonl').read_text().splitlines()
    import json
    seen, training = set(), []
    assert len(selected) == len(cfg['rows']) == 160
    for i, (line, (tokens, features)) in enumerate(zip(selected, cfg['rows'], strict=True)):
        row = json.loads(line)
        if row['source'] not in seen:
            seen.add(row['source'])
            assert vocab.encode(row['text']) == tokens.tolist()
            training.append((f'train-{i+1:03}', f'T{len(seen)}', row['text'], features, None))
            if len(training) == 8:
                break
    assert dev and len(training) == 8
    write_json(out / 'diagnostic-protocol.json', {
        'parent': archived['sha256'], 'train_manifest': cfg['selection_sha256'],
        'dev': [r[0] for r in dev], 'train': [r[0] for r in training],
        'priority': 'timing first when >=2 utterances in each split have a unit >50% of forced alignment',
        'controls': 'same proportional durations for all content controls; amplify global within-block RMS; permute real residual separately per block; mean and temporal order otherwise held where applicable',
        'rescue': 'at least one fewer edit than total-length-only; grade separately by split',
        'shuffle_seed': 21300,
    })
    audio = out / 'diagnostic-audio'
    audio.mkdir(mode=0o700)
    dec, voc = previous.load_voc_and_decoder()
    asr, pin = asr_from_pilot()
    records, private = [], []
    for serial, (key, scene, text, features, prior) in enumerate(dev + training):
        torch.set_num_threads(6)
        base, n, meta = predict(net, 'new', text, vocab)
        assert not meta['unknown']
        ids = vocab.encode(text)
        tokens = torch.tensor([ids]); lens = torch.tensor([len(ids)])
        h, proto, _ = net.encode(tokens, lens)
        ref = features.float().unsqueeze(0)
        frames = ref.size(1)
        proportional = frame_counts(meta['predicted_durations'], frames)
        inferred = net.align(proto, (ref-net.center)/net.scale, lens, torch.tensor([frames]))[0].tolist()
        fixed = at_counts(net, h, proto, proportional)
        tracks = {'original': base, 'total_only': fixed, 'reference': ref,
                  'inferred_counts': at_counts(net, h, proto, inferred)}
        more, variation = split_control(fixed, ref, proportional, 21300 + serial)
        tracks.update(more)
        audio_meta = {k: previous.render(dec, voc, y, y.size(1), audio / f'{key}-{k}.wav')
                      for k, y in tracks.items()}
        if prior:
            for k, old_key in [('original', 'prediction'), ('reference', 'real_features')]:
                assert audio_meta[k]['sha256'] == prior[old_key]['sha256'], f'{key} {k} WAV mismatch'
        torch.set_num_threads(2)
        hypotheses = dict(zip(tracks, recognize(out, asr, list(audio_meta.values())), strict=True))
        normalized = c.normalize_text(text)
        scores = {k: c.edit_counts(normalized, h) | {'frames': audio_meta[k]['frames'],
                                                      'seconds': audio_meta[k]['seconds']}
                  for k, h in hypotheses.items()}
        assignment = concentration(inferred, ids, vocab)
        records.append({'id': key, 'scene': scene, 'split': 'dev' if prior else 'train',
                        'characters': len(normalized), 'scores': scores, 'variation': variation,
                        'assignment': assignment, 'proportional_counts': proportional,
                        'inferred_counts': inferred})
        private.append({'id': key, 'text': text, 'hypotheses': hypotheses})
        print(key, {k: v['edit_distance'] for k, v in scores.items()}, assignment, flush=True)
    counts = {split: sum(2 * r['assignment']['longest'] > r['assignment']['whole_frames']
                         for r in records if r['split'] == split) for split in ('dev', 'train')}
    both_concentrated = min(counts.values()) >= 2
    write_json(out / 'diagnostic-private.json', private)
    write_json(out / 'diagnostic.json', {'status': 'completed', 'asr': pin, 'cases': records,
                                        'over_half': counts, 'first_route': 'timing' if both_concentrated else 'delta'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    main(p.parse_args().work)
