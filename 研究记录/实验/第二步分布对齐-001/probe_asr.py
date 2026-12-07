#!/usr/bin/env python3
"""ASR probe for isolated words and the long-case variants."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import soundfile as sf

ROOT = Path('/data/wsl/语音信息合成')
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
sys.path[:0] = [str(ROOT / '实验/整句续练对照-001'), str(ROOT / '程序/SIP-VoiceClone')]
import compare as c  # noqa: E402

WORDS = ['拥挤', '真实', '特别真实', '特真实', '特别多', '人特别多', '真实感', '拥挤感']
LONG = {
    'parent': ROOT / '实验/第二步分布对齐-T32-001/eval-duration/audio/ac027f5198b56c5f-parent-final.wav',
    'E-1.2x-0.30': ROOT / '实验/第二步时长续训-T32-001/paced-test/long-speed1.2-gap0.3.wav',
    'F-1.2x-0.45': ROOT / '实验/第二步时长续训-T32-001/paced-test/long-speed1.2-gap0.45.wav',
}


def main() -> int:
    asr = c.VerifiedASR(repo=c.find_repo(ROOT, None),
                        model_dir=ROOT / '模型/ASR-project-verified-001',
                        device='cpu', dtype='float32', batch_size=2, max_new_tokens=256, language='Chinese')
    asr.load()
    rows = []
    for word in WORDS:
        path = ROOT / '实验/第二步时长续训-T32-001/word-probe' / f'{word}.wav'
        wav = c.read_mono(path, 16000)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp) / 'w.wav'
            sf.write(tmp, c.loudness_match(wav), 16000, subtype='PCM_16')
            got = asr.transcribe([tmp])[0]['text']
        rows.append({'kind': 'word', 'word': word, 'asr': got})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    for name, path in LONG.items():
        wav = c.read_mono(path, 16000)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp) / 'w.wav'
            sf.write(tmp, c.loudness_match(wav), 16000, subtype='PCM_16')
            got = asr.transcribe([tmp])[0]['text']
        rows.append({'kind': 'long', 'name': name, 'asr': got})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    out = ROOT / '实验/第二步时长续训-T32-001/word-probe/asr.json'
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
