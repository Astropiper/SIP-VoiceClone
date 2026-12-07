#!/usr/bin/env python3
"""Transcribe every WAV in a directory with the project's verified ASR."""
from __future__ import annotations

import argparse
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    asr = c.VerifiedASR(repo=c.find_repo(ROOT, None),
                        model_dir=ROOT / '模型/ASR-project-verified-001',
                        device='cpu', dtype='float32', batch_size=2, max_new_tokens=256, language='Chinese')
    asr.load()
    rows = []
    for path in sorted(args.dir.glob('*.wav')):
        wav = c.read_mono(path, 16000)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp) / 'w.wav'
            sf.write(tmp, c.loudness_match(wav), 16000, subtype='PCM_16')
            got = asr.transcribe([tmp])[0]['text']
        rows.append({'name': path.stem, 'asr': got})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
