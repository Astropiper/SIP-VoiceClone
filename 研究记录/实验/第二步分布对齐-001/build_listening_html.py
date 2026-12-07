#!/usr/bin/env python3
"""Build a self-contained local listening page for a few fixed development cases.

Audio is embedded as base64 WAV; the HTML is self-contained and can be opened
with file://.  Run on the server with the CPU runtime that has soundfile/scipy.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path('/data/wsl/语音信息合成')
PAIR = ROOT / '实验/整句续练对照-001'
RENDER = ROOT / '实验/第二步分布对齐-T32-001/render-full/audio'
OUT = ROOT / '实验/第二步分布对齐-T32-001/听音-本地.html'

# Selected for diversity: weak/strong short, normal, longer, and the 11.19 s long case.
SELECTED = [
    ('1972a9e69a1a7da4', '1.47 秒短句；新③声纹略降，用来看边界'),
    ('955683476619be66', '1.80 秒短句；新③声纹提升最大'),
    ('cac23e0bc0f39c87', '4.00 秒普通句；带问号/停顿'),
    ('a5fc851081f4003b', '5.33 秒较长句；句尾容易拖'),
    ('ac027f5198b56c5f', '11.19 秒长句；旧版“特真实/啊”拖尾的代表'),
]

TRACKS = [
    ('original', '原音', 'A'),
    ('d-wide', '旧② D + 旧③', 'B'),
    ('exp12-wide', '扩量12k + 旧③', 'C'),
    ('exp12-final', '扩量12k + 新③ final', 'D'),
]


def normalize(path: Path) -> tuple[np.ndarray, int, float]:
    wave, rate = sf.read(path, dtype='float32', always_2d=True)
    wave = wave.mean(axis=1)
    if rate != 24000:
        if rate != 16000:
            raise ValueError(f'unexpected sample rate {rate}: {path}')
        wave = resample_poly(wave, 3, 2)
    rms = math.sqrt(float(np.mean(wave.astype(np.float64) ** 2)) + 1e-20)
    wave = wave * (10 ** (-20 / 20) / rms)
    peak = float(np.max(np.abs(wave)))
    if peak > 10 ** (-1 / 20):
        wave = wave * (10 ** (-1 / 20) / peak)
    wave = np.clip(wave, -1, 1)
    return wave, 24000, len(wave) / 24000


def wav_data_uri(wave: np.ndarray) -> str:
    import io

    buffer = io.BytesIO()
    sf.write(buffer, wave, 24000, format='WAV', subtype='PCM_16')
    return 'data:audio/wav;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def main() -> int:
    cases = {row['segment_id']: row for row in
             (json.loads(line) for line in (PAIR / 'cases.jsonl').read_text().splitlines() if line.strip())}
    data = []
    for case_id, note in SELECTED:
        case = cases[case_id]
        tracks = []
        for role, label, blind in TRACKS:
            if role == 'original':
                path = Path(case['audio'])
            else:
                path = RENDER / f'{case_id}-{role}.wav'
            wave, rate, seconds = normalize(path)
            tracks.append({'role': role, 'label': label, 'blind': blind,
                           'src': wav_data_uri(wave), 'seconds': round(seconds, 3)})
        data.append({'id': case_id, 'text': case['text'],
                     'duration_s': case['duration_s'], 'note': note, 'tracks': tracks})

    payload = json.dumps({'cases': data, 'tracks': [t[1] for t in TRACKS],
                          'blind': [t[2] for t in TRACKS]}, ensure_ascii=False)
    html = TEMPLATE.replace('__DATA__', payload)
    OUT.write_text(html)
    print(f'wrote {OUT} {OUT.stat().st_size} bytes, {len(data)} cases')
    return 0


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第二步候选人工筛选 · 本地</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--muted:#687083;--line:#dfe3ea;--good:#166534;--warn:#9a3412}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,BlinkMacSystemFont,"Noto Sans SC",sans-serif;padding:20px}
main{max-width:1100px;margin:0 auto}
h1{font-size:24px;margin:0 0 8px}
h2{font-size:18px;margin:26px 0 8px}
.note{color:var(--muted);margin:0 0 14px}
.summary{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:14px 0}
.summary table{border-collapse:collapse;margin-top:8px;font-size:14px}
.summary td,.summary th{border-bottom:1px solid var(--line);padding:4px 10px;text-align:left}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0;align-items:center}
button{border:1px solid var(--line);background:#fff;color:var(--ink);border-radius:7px;padding:7px 12px;font-size:14px;cursor:pointer}
button:hover{background:#f3f4f6}
#status{color:var(--muted);font-size:13px}
.case{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:16px 0}
.case h3{margin:0 0 4px;font-size:17px}
.case .text{font-size:15px;margin:6px 0 10px}
.case .note{font-size:13px;margin:0 0 10px}
.track{border-top:1px solid var(--line);padding:10px 0;display:grid;grid-template-columns:92px 1fr;gap:12px;align-items:center}
.track:first-of-type{border-top:0}
.badge{display:inline-block;min-width:22px;text-align:center;border-radius:5px;background:#eef2ff;color:#3730a3;font-weight:700;padding:2px 6px;margin-right:6px}
.model-label{font-weight:600}
.blind-label{display:none}
body.blind .model-label{display:none}
body.blind .blind-label{display:inline}
audio{width:100%;max-width:620px}
.form{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;margin-top:12px;border-top:1px solid var(--line);padding-top:12px}
.form label{font-size:14px;color:var(--muted);display:block}
.form select,.form textarea{width:100%;margin-top:4px;padding:6px;border:1px solid var(--line);border-radius:6px;font:inherit;background:#fff}
.form textarea{min-height:48px;resize:vertical}
details{margin:18px 0}
summary{cursor:pointer;font-weight:600}
.key{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin-top:8px}
</style>
</head>
<body>
<main>
<h1>第二步候选人工筛选</h1>
<p class="note">5 个固定开发句，每句 4 轨：原音 / 旧②D+旧③ / 扩量12k+旧③ / 扩量12k+新③ final。建议戴耳机；先盲听，再展开答案键。</p>

<div class="summary">
<b>本轮机器评估摘要</b>
<table>
<tr><th>项目</th><th>结果</th></tr>
<tr><td>扩量 12k 读字</td><td>短句 5/359、原九段 9/148、长段 97/582（旧 D：45 / 23 / 201）</td></tr>
<tr><td>旧③声纹</td><td>0.7132，低于 0.7155 门</td></tr>
<tr><td>新③ final 声纹</td><td>0.7365，高于 C7 父档 0.7355</td></tr>
<tr><td>9 段机器听写</td><td>旧③ 9/148 → 新③ 7/148</td></tr>
<tr><td>数据分布</td><td>扩量平均行长 6.70s（旧 4.04s）；8–12s 占 36.6%（旧 0%）</td></tr>
</table>
<p class="note" style="margin:8px 0 0">机器指标不是人耳结论；这一轮只选 5 句做人工初筛。</p>
</div>

<div class="controls">
<button id="blind">隐藏/显示模型标签</button>
<button id="reset">重置</button>
<button id="copy">复制评估结果</button>
<span id="status"></span>
</div>

<div id="cases"></div>

<details>
<summary>答案键（先听完再展开）</summary>
<div class="key">
A = 原音；B = 旧② D + 旧③；C = 扩量 12k + 旧③；D = 扩量 12k + 新③ final。<br>
建议重点：字是否读对、音色像不像本人、有没有电音/毛刺、长句尾部是否拖或断。
</div>
</details>

<p class="note">音频已嵌入本页，仅用于本机人工筛选；不另发原始音频或权重。</p>
</main>
<script>
const DATA = __DATA__;

function esc(s){return String(s).replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}

function build(){
  const root = document.getElementById('cases');
  DATA.cases.forEach((c, i) => {
    const box = document.createElement('section');
    box.className = 'case';
    box.innerHTML = `<h3>${i+1}. ${c.duration_s.toFixed(2)} 秒</h3>
      <div class="text">${esc(c.text)}</div>
      <div class="note">${esc(c.note)}</div>`;
    c.tracks.forEach((t, j) => {
      const row = document.createElement('div');
      row.className = 'track';
      row.innerHTML = `<div><span class="badge">${t.blind}</span>
        <span class="model-label">${esc(t.label)}</span>
        <span class="blind-label">${t.blind} 轨</span></div>
        <div><audio controls preload="metadata" src="${t.src}"></audio>
        <span class="note">${t.seconds.toFixed(2)}s</span></div>`;
      box.appendChild(row);
    });
    const form = document.createElement('div');
    form.className = 'form';
    form.innerHTML = `
      <label>最清楚（字最准）
        <select id="${c.id}-clear"><option value="">请选择</option>${DATA.blind.map(x=>`<option>${x}</option>`).join('')}</select>
      </label>
      <label>最像本人（音色）
        <select id="${c.id}-speaker"><option value="">请选择</option>${DATA.blind.map(x=>`<option>${x}</option>`).join('')}</select>
      </label>
      <label>最不自然/最电音
        <select id="${c.id}-artifact"><option value="">请选择</option>${DATA.blind.map(x=>`<option>${x}</option>`).join('')}<option value="none">无</option></select>
      </label>
      <label>备注
        <textarea id="${c.id}-note" placeholder="可选：哪一句、哪个字、什么感觉"></textarea>
      </label>`;
    box.appendChild(form);
    root.appendChild(box);
  });
}

function collect(){
  return Object.fromEntries(DATA.cases.map(c => [c.id, {
    clear: document.getElementById(c.id+'-clear').value,
    speaker: document.getElementById(c.id+'-speaker').value,
    artifact: document.getElementById(c.id+'-artifact').value,
    note: document.getElementById(c.id+'-note').value
  }]));
}

document.getElementById('blind').onclick = () => document.body.classList.toggle('blind');
document.getElementById('reset').onclick = () => { if(confirm('清空所有选择？')) location.reload(); };
document.getElementById('copy').onclick = async () => {
  const text = JSON.stringify(collect(), null, 2);
  try { await navigator.clipboard.writeText(text); document.getElementById('status').textContent = '已复制到剪贴板'; }
  catch(e) {
    const ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta); ta.select();
    document.execCommand('copy'); ta.remove(); document.getElementById('status').textContent = '已复制（兼容模式）';
  }
};
build();
</script>
</body>
</html>
'''

if __name__ == '__main__':
    raise SystemExit(main())
