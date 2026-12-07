#!/usr/bin/env python3
"""Build a self-contained listening page from render_selected.py output."""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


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
    return np.clip(wave, -1, 1), 24000, len(wave) / 24000


def data_uri(wave: np.ndarray) -> str:
    buffer = io.BytesIO()
    sf.write(buffer, wave, 24000, format='WAV', subtype='PCM_16')
    return 'data:audio/wav;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def main() -> int:
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'manifest.json').read_text())
    audio = root / 'audio'
    payload_cases = []
    for case in manifest['cases']:
        tracks = []
        roles = []
        if case['id'] in manifest.get('original', {}):
            roles.append(('original', '原音'))
        roles += [(track['name'], track['label']) for track in manifest['tracks']]
        for index, (role, label) in enumerate(roles):
            path = audio / (manifest['original'][case['id']] if role == 'original' else f'{role}/{case["id"]}.wav')
            wave, rate, seconds = normalize(path)
            tracks.append({
                'role': role,
                'label': label,
                'blind': chr(ord('A') + index),
                'src': data_uri(wave),
                'seconds': round(seconds, 3),
            })
        payload_cases.append({**case, 'tracks': tracks})
    payload = {'cases': payload_cases}
    html = TEMPLATE.replace('__DATA__', json.dumps(payload, ensure_ascii=False))
    out = root / '听音-final重评.html'
    out.write_text(html)
    print(f'wrote {out} {out.stat().st_size} bytes, {len(payload_cases)} cases')
    return 0


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第二步 final 重评 · 人工试听</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--muted:#687083;--line:#dfe3ea}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,BlinkMacSystemFont,"Noto Sans SC",sans-serif;padding:20px}
main{max-width:1100px;margin:0 auto}
h1{font-size:24px;margin:0 0 8px}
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
.track{border-top:1px solid var(--line);padding:10px 0;display:grid;grid-template-columns:96px 1fr;gap:12px;align-items:center}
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
<h1>第二步 final 重评 · 人工试听</h1>
<p class="note">6 个固定开发句。每句按顺序给出可用轨：原音（仅 0002 有真实录音）/ C7 父档 / 旧② D / 扩量6k / 扩量12k；全部过最新 ③ <code>final</code>。先点“隐藏模型标签”盲听，再展开答案键。</p>

<div class="summary">
<b>机器侧：全开发集已过 <code>final</code> ③ 重评（73 条渲染）</b>
<table>
<tr><th>臂</th><th>短句/359</th><th>九段/148</th><th>换词/12</th><th>长段/582</th><th>final 声纹</th></tr>
<tr><td>C7 父档 4k</td><td>53</td><td>17</td><td>6</td><td>213</td><td>0.7546</td></tr>
<tr><td>D 旧版 6k</td><td>60</td><td>18</td><td>7</td><td>195</td><td>0.7525</td></tr>
<tr><td>control 12k</td><td>56</td><td>22</td><td>8</td><td>216</td><td>0.7628</td></tr>
<tr><td>扩量 6k</td><td>5</td><td>6</td><td>10</td><td>98</td><td>0.7303</td></tr>
<tr><td><b>扩量 12k</b></td><td><b>8</b></td><td><b>7</b></td><td><b>11</b></td><td><b>94</b></td><td><b>0.7365</b></td></tr>
</table>
<p class="note" style="margin:8px 0 0">门槛 = C7+final 0.7546 − 0.02 = 0.7346；扩量12k 过线 0.0019，扩量6k 差 0.0043。`decision=retain_candidate`，保留扩量12k。机器指标不是人耳结论；569 段测试未跑。</p>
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
按每句实际出现的顺序：A = 原音（仅 0002）；其余为 C7 父档 → 旧② D → 扩量6k → 扩量12k。没有原音的句子从 C7 开始编号。<br>
建议重点：字是否读对、换词是否真的读成目标词、音色像不像本人、有没有电音/毛刺、长句尾部是否拖或断。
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
    const duration = c.duration_s ? `${Number(c.duration_s).toFixed(2)} 秒` : `${c.chars} 字`;
    box.innerHTML = `<h3>${i+1}. ${duration}</h3>
      <div class="text">${esc(c.text)}</div>
      <div class="note">${esc(c.note)}</div>`;
    c.tracks.forEach(t => {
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
    const options = c.tracks.map(t => `<option>${t.blind}</option>`).join('');
    form.innerHTML = `
      <label>最清楚（字最准）
        <select id="${c.id}-clear"><option value="">请选择</option>${options}</select>
      </label>
      <label>最像本人（音色）
        <select id="${c.id}-speaker"><option value="">请选择</option>${options}</select>
      </label>
      <label>最不自然/最电音
        <select id="${c.id}-artifact"><option value="">请选择</option>${options}<option value="none">无</option></select>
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
