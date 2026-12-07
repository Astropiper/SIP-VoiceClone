#!/usr/bin/env python3
"""Summarize duration-arm evaluation: long-case length/pause, short ratios, ASR, speaker."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path('/data/wsl/语音信息合成')
sys.path.insert(0, str(ROOT / '实验/第二步四路对照-001/code'))
import run_four_tracks as rt  # noqa: E402

LONG = 'ac027f5198b56c5f'
SHORT = ['1972a9e69a1a7da4', '955683476619be66', 'cac23e0bc0f39c87', 'a5fc851081f4003b']


def main() -> int:
    base = Path(sys.argv[1])
    metrics = json.loads((base / 'metrics.json').read_text())
    asr = json.loads((base / 'asr-duration.json').read_text())
    rows = metrics['rows']
    models = metrics['models']
    real = {}
    for row in rows:
        if row.get('decoder') == 'final' and row.get('model') == models[0]:
            real.setdefault(row['case'], row.get('duration_s'))
    asr_by = {}
    for row in asr['rows']:
        if 'edits' in row:
            key = row['pair']
            asr_by.setdefault(key, {'edits': 0, 'chars': 0})
            asr_by[key]['edits'] += row['edits']
            asr_by[key]['chars'] += row['chars']
    summary = {}
    for model in models:
        selected = [row for row in rows if row.get('model') == model and row.get('decoder') == 'final']
        long_row = next((row for row in selected if row['case'] == LONG), None)
        short_ratios = {}
        for case in SHORT:
            row = next((row for row in selected if row['case'] == case), None)
            if row and real.get(case):
                short_ratios[case] = row['seconds'] / real[case]
        pause = None
        audio = base / 'audio' / f'{LONG}-{model}-final.wav'
        if audio.exists():
            pause = rt.pause_metrics(audio, rt.PAUSE_MIN_S)
        summary[model] = {
            'long_seconds': long_row['seconds'] if long_row else None,
            'long_ratio': (long_row['seconds'] / real[LONG]) if long_row and real.get(LONG) else None,
            'long_pause_count': pause['pause_count'] if pause else None,
            'long_speech_span': pause['speech_span_s'] if pause else None,
            'long_pause_ratio': pause['pause_ratio'] if pause else None,
            'short_duration_ratios': short_ratios,
            'speaker_median': statistics.median([row['speaker_template'] for row in selected if 'speaker_template' in row]),
            'asr_edits': asr_by.get(f'{model}-final', {}).get('edits'),
            'asr_chars': asr_by.get(f'{model}-final', {}).get('chars'),
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    (base / 'summary-duration.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
