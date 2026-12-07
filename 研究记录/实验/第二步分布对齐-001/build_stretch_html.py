#!/usr/bin/env python3
"""Build a page combining B's pronunciation with E's pacing via waveform stretch."""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path('/data/wsl/语音信息合成')
CASE = 'ac027f5198b56c5f'
CASE_AUDIO = None
for line in (ROOT / '实验/整句续练对照-001/cases.jsonl').read_text().splitlines():
    row = json.loads(line)
    if row['segment_id'] == CASE:
        CASE_AUDIO = Path(row['audio'])
        break
EVAL = ROOT / '实验/第二步分布对齐-T32-001/eval-duration/audio'
FULL = ROOT / '实验/第二步时长续训-T32-001/paced-full'
STRETCH = ROOT / '实验/第二步时长续训-T32-001/stretch-b'
OUT = ROOT / '实验/第二步分布对齐-T32-001/听音-B拉伸.html'

TRACKS = [
    ('original', '原音', CASE_AUDIO),
    ('b', 'B：不切句、原速（发音最好，6.60s）', EVAL / f'{CASE}-parent-final.wav'),
    ('c', 'C：整句模型 1.3×/0.45（自然/音色最好，10.79s）', FULL / 'full-speed1.3-gap0.45.wav'),
    ('d', 'D：B 波形拉伸 1.25×/0.65（11.49s）', STRETCH / 'stretch-b-speed1.25-gap0.65.wav'),
    ('e', 'E：B 波形拉伸 1.3×/0.52（11.17s）', STRETCH / 'stretch-b-speed1.3-gap0.52.wav'),
    ('f', 'F：B 波形拉伸 1.3×/0.45（10.82s）', STRETCH / 'stretch-b-speed1.3-gap0.45.wav'),
]


def normalize(path: Path):
    wave, rate = sf.read(path, dtype='float32', always_2d=True)
    wave = wave.mean(axis=1)
    if rate != 24000:
        from scipy.signal import resample_poly
        wave = resample_poly(wave, 3, 2)
    rms = math.sqrt(float(np.mean(wave.astype(np.float64) ** 2)) + 1e-20)
    wave = wave * (10 ** (-20 / 20) / rms)
    peak = float(np.max(np.abs(wave)))
    if peak > 10 ** (-1 / 20):
        wave = wave * (10 ** (-1 / 20) / peak)
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(wave, -1, 1), 24000, format='WAV', subtype='PCM_16')
    return 'data:audio/wav;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii'), len(wave) / 24000


def main() -> int:
    tracks = []
    for role, label, path in TRACKS:
        src, seconds = normalize(path)
        tracks.append({'role': role, 'label': label, 'src': src, 'seconds': round(seconds, 3)})
    payload = json.dumps({'text': '但是我梦到食堂人特别多,特别拥挤,那种感觉特别真实,特真实,啊,好明显的焦虑是吗?',
                          'tracks': tracks}, ensure_ascii=False)
    OUT.write_text(TEMPLATE.replace('__DATA__', payload))
    print(f'wrote {OUT} {OUT.stat().st_size} bytes')
    return 0


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>B 发音 + E 节奏</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--muted:#687083;--line:#dfe3ea}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,BlinkMacSystemFont,"Noto Sans SC",sans-serif;padding:20px}
main{max-width:900px;margin:0 auto}
h1{font-size:23px;margin:0 0 8px}
.note{color:var(--muted);margin:0 0 14px}
.focus{background:#fff8e8;border:1px solid #ead9ad;border-radius:9px;padding:10px 14px;margin:12px 0}
.summary{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:14px 0}
table{border-collapse:collapse;font-size:14px;margin-top:6px}
td,th{border-bottom:1px solid var(--line);padding:4px 10px;text-align:left}
.controls{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}
button{border:1px solid var(--line);background:#fff;border-radius:7px;padding:7px 12px;font-size:14px;cursor:pointer}
button:hover{background:#f3f4f6}
.track{background:var(--card);border:1px solid var(--line);border-radius:9px;padding:12px;margin:10px 0}
.track .label{font-weight:600;margin-bottom:6px}
.track .real{display:none;color:var(--muted);font-weight:400;font-size:13px}
body.blind .model-label{display:none}
body.blind .real{display:inline}
audio{width:100%;max-width:680px}
.form{margin:16px 0;background:var(--card);border:1px solid var(--line);border-radius:9px;padding:12px}
.form label{display:block;margin:6px 0;font-size:14px}
select,textarea{font:inherit;padding:5px;border:1px solid var(--line);border-radius:6px;background:#fff}
textarea{width:100%;min-height:56px}
</style>
</head>
<body class="blind">
<main>
<h1>B 的发音 + E 的节奏</h1>
<p class="note">B 发音最好但只有 6.60 秒；C（整句模型 1.3×）自然/音色最好。D–F 是 B 原速生成后只做波形时间拉伸，再插逗号停顿，试图保留 B 的发音、拿到 C 的节奏。</p>
<div class="focus"><b>重点听：</b>D/E/F 的“拥挤”“真实”“特别真实”“特真实”是否仍像 B；整体是否接近 C 的自然度。波形拉伸只改速度，不改模型声学特征。</div>
<div class="summary">
<table>
<tr><th>版本</th><th>总时长</th><th>停顿</th></tr>
<tr><td>原音</td><td>11.19 s</td><td>6 次，25.8%</td></tr>
<tr><td>B：不切句、原速</td><td>6.60 s</td><td>1 次</td></tr>
<tr><td>C：整句模型 1.3×/0.45</td><td>10.79 s</td><td>5 次，23.7%</td></tr>
<tr><td>D：B 拉伸 1.25×/0.65</td><td>11.49 s</td><td>5 次，29.8%</td></tr>
<tr><td>E：B 拉伸 1.3×/0.52</td><td>11.17 s</td><td>5 次，24.8%</td></tr>
<tr><td>F：B 拉伸 1.3×/0.45</td><td>10.82 s</td><td>5 次，22.4%</td></tr>
</table>
</div>
<div class="controls">
<button id="blind">隐藏/显示标签</button>
<button id="copy">复制评估结果</button>
<span id="status" class="note"></span>
</div>
<div id="tracks"></div>
<div class="form">
<label>四个词最像的一轨：<select id="words"><option value="">请选择</option></select></label>
<label>整体最自然的一轨：<select id="natural"><option value="">请选择</option></select></label>
<label>最像本人的一轨：<select id="speaker"><option value="">请选择</option></select></label>
<label>备注：<textarea id="note" placeholder="拉伸有没有机械/电音；四个词是否保持 B 的发音"></textarea></label>
</div>
</main>
<script>
const DATA = __DATA__;
const root = document.getElementById('tracks');
DATA.tracks.forEach((t, i) => {
  const box = document.createElement('div'); box.className = 'track';
  box.innerHTML = `<div class="label"><span class="model-label">${t.label}</span><span class="real">${String.fromCharCode(65+i)} 轨</span>
    <span class="note">${t.seconds.toFixed(2)}s</span></div>
    <audio controls preload="metadata" src="${t.src}"></audio>`;
  root.appendChild(box);
  for (const id of ['words','natural','speaker']) {
    const opt = document.createElement('option');
    opt.value = String.fromCharCode(65+i); opt.textContent = `${String.fromCharCode(65+i)}（${t.seconds.toFixed(2)}s）`;
    document.getElementById(id).appendChild(opt);
  }
});
document.getElementById('blind').onclick = () => document.body.classList.toggle('blind');
document.getElementById('copy').onclick = async () => {
  const text = JSON.stringify({words: document.getElementById('words').value,
    natural: document.getElementById('natural').value, speaker: document.getElementById('speaker').value,
    note: document.getElementById('note').value}, null, 2);
  try { await navigator.clipboard.writeText(text); }
  catch(e) { const ta=document.createElement('textarea'); ta.value=text; document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove(); }
  document.getElementById('status').textContent = '已复制';
};
</script>
</body>
</html>
'''


if __name__ == '__main__':
    raise SystemExit(main())
