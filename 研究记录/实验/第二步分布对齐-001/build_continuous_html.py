#!/usr/bin/env python3
"""Build a clean speed ladder: B waveform-stretched, no inserted pauses."""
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
CLEAN = ROOT / '实验/第二步时长续训-T32-001/clean-pause'
OUT = ROOT / '实验/第二步分布对齐-T32-001/听音-连续拉伸.html'

TRACKS = [
    ('original', '原音（有背景音乐）', CASE_AUDIO),
    ('b', 'B：不切句、原速（发音/自然最好，6.60s）', EVAL / f'{CASE}-parent-final.wav'),
    ('s1.4', 'B 连续拉伸 1.4×（9.24s）', CLEAN / 'b-clean-speed1.40-gap0.00.wav'),
    ('s1.5', 'B 连续拉伸 1.5×（9.90s）', CLEAN / 'b-clean-speed1.50-gap0.00.wav'),
    ('s1.6', 'B 连续拉伸 1.6×（10.56s）', CLEAN / 'b-clean-speed1.60-gap0.00.wav'),
    ('s1.7', 'B 连续拉伸 1.7×（11.22s）', CLEAN / 'b-clean-speed1.70-gap0.00.wav'),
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
<title>连续拉伸：不插停顿</title>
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
<h1>连续拉伸：不插停顿</h1>
<p class="note">不再用任何原音停顿片段，也不插入任何静音；只把 B 整段波形时间拉伸。背景音乐不会从原音停顿里带进来。默认盲听。</p>
<div class="focus"><b>重点听：</b>1.4×–1.7× 哪一档开始明显机械/电音；四个词是否还像 B；整体能不能接受。1.7× 总时长 11.22 秒，但只有 B 自己的 1 次自然停顿，没有后插停顿。</div>
<div class="summary">
<table>
<tr><th>版本</th><th>总时长</th><th>停顿</th></tr>
<tr><td>原音</td><td>11.19 s</td><td>6 次，25.8%</td></tr>
<tr><td>B：不切句、原速</td><td>6.60 s</td><td>1 次</td></tr>
<tr><td>1.4× 连续</td><td>9.24 s</td><td>1 次</td></tr>
<tr><td>1.5× 连续</td><td>9.90 s</td><td>1 次</td></tr>
<tr><td>1.6× 连续</td><td>10.56 s</td><td>1 次</td></tr>
<tr><td>1.7× 连续</td><td>11.22 s</td><td>1 次</td></tr>
</table>
<p class="note" style="margin:8px 0 0">ASR 在 1.4–1.7× 都能正确写出“特别拥挤/特别真实/特真实”；没有后插停顿，所以不会切字。</p>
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
<label>备注：<textarea id="note" placeholder="哪档开始机械/电音；有没有背景音乐"></textarea></label>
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
