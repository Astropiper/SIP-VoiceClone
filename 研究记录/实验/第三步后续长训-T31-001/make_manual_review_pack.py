#!/usr/bin/env python3
"""Stage-3 manual review pack: 8 train, 12 valid, all 569 test clips.

Generates a self-contained HTML with original/reference/prediction tracks for
the selected model checkpoints. For train/valid there are no rendered model
tracks in score/, so 'original' is generated from the source if available;
if source audio is unavailable the page marks the track missing. Test uses
the frozen rendered A185k/B190k test directories.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import html
import io
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

NEW = Path('/data/wsl/语音信息合成/实验/第三步后续长训-T31-001')


def key(row):
    return hashlib.sha256(str(Path(row['audio']).resolve()).encode()).hexdigest()


def load_wav(path):
    wave, rate = sf.read(path, dtype='float32', always_2d=True)
    if wave.shape[1] != 1:
        wave = wave.mean(axis=1, keepdims=True)
    if rate != 24000:
        from scipy.signal import resample_poly
        wave = resample_poly(wave[:, 0], 24000, rate).astype(np.float32)
    else:
        wave = wave[:, 0].copy()
    return wave


def normalize(wave):
    rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2) + 1e-20))
    wave = wave * (10 ** (-20 / 20) / rms)
    peak = float(np.max(np.abs(wave)))
    ceiling = 10 ** (-1 / 20)
    if peak > ceiling:
        wave = wave * (ceiling / peak)
    return wave


def uri(path=None, wave=None):
    if path is not None:
        if not Path(path).is_file():
            return ''
        wave = load_wav(path)
    stream = io.BytesIO()
    sf.write(stream, normalize(wave), 24000, format='WAV', subtype='PCM_16')
    return 'data:audio/wav;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-manifest', type=Path, required=True)
    parser.add_argument('--valid-manifest', type=Path, required=True)
    parser.add_argument('--test-manifest', type=Path, default=NEW / 'split/test.jsonl')
    parser.add_argument('--test-pred-a', type=Path, default=NEW / 'score/200k-natural-test')
    parser.add_argument('--test-pred-b', type=Path, default=NEW / 'score/200k-natural-seed30-test')
    parser.add_argument('--test-reference', type=Path, default=NEW / 'score/200k-natural-test')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--answer', type=Path, required=True)
    parser.add_argument('--include-test', action='store_true')
    args = parser.parse_args()

    groups = [('训练抽样', args.train_manifest), ('验证抽样', args.valid_manifest)]
    if args.include_test:
        groups.append(('测试全集', args.test_manifest))

    answer = {'source': 'stage3 final review pack', 'groups': []}
    sections = []
    total_clips = 0
    for group_name, manifest in groups:
        cards = []
        for index, row in enumerate(rows(manifest), 1):
            ident = key(row)
            text = html.escape(row.get('text') or '（无文字）')
            tracks = {}
            if group_name == '测试全集':
                for role, directory, suffix in [
                    ('原音', args.test_pred_a, '-original.wav'),
                    ('真实 Mel 重发声', args.test_reference, '-reference.wav'),
                    ('A185k 预测', args.test_pred_a, '-prediction.wav'),
                    ('B190k 预测', args.test_pred_b, '-prediction.wav'),
                ]:
                    tracks[role] = uri(directory / f'{ident}{suffix}')
            else:
                note = '此组没有冻结的模型渲染；只放源音频（如远端可访问）。'
                tracks['源音频'] = uri(row['audio']) if Path(row['audio']).is_file() else ''
                if not tracks['源音频']:
                    note += ' 当前容器未挂载源 FLAC，源轨留空。'
                tracks['__note__'] = note
            total_clips += 1
            answer['groups'].append({'group': group_name, 'index': index, 'key': ident,
                                     'duration_s': row['duration_s'], 'source': row.get('source', ''),
                                     'text': row.get('text') or '', 'tracks': list(tracks)})
            buttons = ''.join(
                f'<button class="t" data-k="{ident}-{i}" data-u="{tracks[role]}"{" disabled" if not tracks[role] else ""}>{role}</button>'
                for i, role in enumerate(tracks) if role != '__note__'
            )
            cards.append(f'''<li data-key="{ident}"><strong>{group_name} #{index}</strong> · {row['duration_s']:.2f}s · {html.escape(row.get('source',''))}
<div class="txt">{text}</div><div class="tracks">{buttons}</div>{('<div class="warn">' + html.escape(tracks['__note__']) + '</div>') if '__note__' in tracks else ''}</li>''')
        sections.append(f'<h2>{group_name}（{len(cards)} 条）</h2><ul class="list">' + ''.join(cards) + '</ul>')

    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>训练3人工检查包</title><style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f4f1ea;color:#1d1d1f;padding:20px}}
h1{{font-size:23px}} h2{{font-size:18px;margin-top:24px}} .note{{color:#666;font-size:13px;line-height:1.6}} .list{{list-style:none;padding:0}}
.list li{{background:#fff;border:1px solid #ddd6c8;border-radius:8px;padding:10px;margin:8px 0;font-size:13px}} .txt{{color:#444;background:#faf8f3;border-radius:6px;padding:6px;margin:6px 0;line-height:1.5}}
.tracks{{display:flex;flex-wrap:wrap;gap:6px}} button{{border:1px solid #c9bfae;background:#fff;border-radius:6px;padding:5px 9px;font-size:12px;cursor:pointer}} button.active{{background:#1d1d1f;color:#fff}} button:disabled{{opacity:.35;cursor:not-allowed}}
.warn{{font-size:12px;color:#8a5a2b;margin-top:6px}} .player{{position:sticky;bottom:0;background:rgba(244,241,234,.97);border-top:1px solid #ddd6c8;padding:12px 0}} audio{{width:100%}}
</style></head><body><h1>训练 3 人工检查包</h1>
<p class="note">训练 8 条 / 验证 12 条按固定种子 3107 抽样；测试 569 条为冻结测试全集。测试集每句有原音、真实 Mel 重发声、A185k、B190k。音频按 RMS −20 dBFS、峰值 ≤−1 dBFS 对齐，只比音色/噪声，不比响度。总 {total_clips} 条。</p>
{''.join(sections)}
<div class="player"><span id="now">未选择</span><audio id="a" controls preload="none"></audio></div>
<script>
document.querySelectorAll('button.t').forEach(b=>b.addEventListener('click',()=>{{if(!b.dataset.u)return;const a=document.getElementById('a');a.src=b.dataset.u;a.load();a.play().catch(()=>{{}});document.getElementById('now').textContent=b.textContent+' · '+b.closest('li').querySelector('strong').textContent;document.querySelectorAll('button.t').forEach(x=>x.classList.remove('active'));b.classList.add('active');}}));
</script></body></html>'''
    args.out.write_text(page, encoding='utf-8')
    args.answer.write_text(json.dumps(answer, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'groups': len(groups), 'clips': total_clips, 'html_bytes': args.out.stat().st_size}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
