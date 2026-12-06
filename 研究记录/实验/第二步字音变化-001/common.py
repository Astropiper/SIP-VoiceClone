"""Reuse the pinned, private CPU pilot without writing to its directory."""
import json
import os
from pathlib import Path
import sys
import tempfile

os.umask(0o077)
ROOT = Path('/data/wsl/语音信息合成')
PILOT = ROOT / '实验/按字序短试-c07KHJ'
PARENT_SHA = 'fdc8edb5aa309aeeb1d461154a5eb61ace67ec730397c6011a26d3d848d948ee'
SCORES_SHA = '7e3874c768bd677f7616b688ef909745ad08e115518fea74ac1a90e59b4ae36b'
sys.path.insert(0, str(PILOT))
from run_trial import load_targets, predict, previous, restore  # noqa: E402
from score_trial import c  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402


def read_json(path):
    return json.loads(path.read_bytes())


write_json = c.exclusive_write_json


def context(threads=5):
    assert 1 <= threads <= 6 and torch.version.cuda is None
    assert all(os.environ.get(k) == '1' for k in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    cfg = load_targets(PILOT)
    vocab = previous.TextVocabulary(cfg['vocab'])
    ck = PILOT / 'new/text-1200.pt'
    assert read_json(ck.with_suffix('.json')) == {'step': 1200, 'sha256': PARENT_SHA}
    return cfg, vocab, restore(ck, 'new', cfg, vocab)


def private_dir(path):
    path = path.resolve(strict=True)
    assert path.is_relative_to(ROOT / '实验') and path != PILOT and not path.is_relative_to(PILOT)
    assert path.stat().st_mode & 0o777 == 0o700
    return path


def frame_counts(counts, total):
    # Largest remainders with a one-frame floor, including when shrinking.
    assert counts and min(counts) >= 1 and len(counts) <= total
    old = sum(counts)
    if old == total:
        return list(counts)
    qr = [divmod(n * total, old) for n in counts]
    sizes = [max(1, q) for q, _ in qr]
    for i in sorted(range(len(counts)), key=lambda i: (-qr[i][1], i)):
        if sum(sizes) >= total:
            break
        sizes[i] += 1
    while sum(sizes) > total:
        i = max((i for i in range(len(counts)) if sizes[i] > 1), key=lambda i: (sizes[i] * old - counts[i] * total, -i))
        sizes[i] -= 1
    return sizes


@torch.inference_mode()
def at_counts(model, h, proto, counts):
    result, length = model.render_frames(h, proto, torch.as_tensor([counts]), previous.CAP)
    assert result.shape == (1, sum(counts), 768) and int(length.item()) == sum(counts)
    return result * model.scale + model.center


def asr_from_pilot():
    path = PILOT / 'scores.json'
    assert c.file_sha256(path) == SCORES_SHA
    settings = read_json(path)['asr']
    recognizer = c.VerifiedASR(repo=c.find_repo(ROOT, None), model_dir=ROOT / '模型/ASR-project-verified-001',
                               **{k: settings[k] for k in ('device', 'dtype', 'batch_size', 'max_new_tokens', 'language')})
    recognizer.load()
    assert recognizer.verification['pinned'] == settings['pinned_model']
    return recognizer, settings['pinned_model']


def recognize(out, asr, items):
    results = []
    for start in range(0, len(items), 2):
        with tempfile.TemporaryDirectory(dir=out) as folder:
            inputs = []
            for j, track in enumerate(items[start:start + 2]):
                path = Path(track['path']).resolve(strict=True)
                assert path.is_relative_to(out) and c.file_sha256(path) == track['sha256']
                wav = c.read_mono(path, 16000)
                assert wav.size and abs(wav.size / 16000 - track['seconds']) < .0002
                target = Path(folder) / f'{j}.wav'
                sf.write(target, c.loudness_match(wav), 16000, subtype='PCM_16')
                inputs.append(target)
            guesses = asr.transcribe(inputs)
            assert len(guesses) == len(inputs)
            for result in guesses:
                assert result['error'] is None and isinstance(result['text'], str)
                results.append(c.normalize_text(result['text']))
    return results
