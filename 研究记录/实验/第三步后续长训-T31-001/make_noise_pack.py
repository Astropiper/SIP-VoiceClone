#!/usr/bin/env python3
"""Build a short 8-clip noise-focused listening page.

Tracks per clip: original, real-Mel re-vocoded reference, and two randomised
predictions (same-data 100k vs A185k). Listener rates "滋滋/底噪" 0-3 for each
track and picks the cleanest/most natural prediction.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import html
import io
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path('/data/wsl/语音信息合成')
NEW = ROOT / '实验/第三步后续长训-T31-001'
OLD = ROOT / '实验/第三步扩量长训-T29-001'
PRED = {'old100k': OLD / 'score/fusion-expanded-diagnostic',
        'A185k': NEW / 'score/200k-natural-diagnostic'}

# Chosen from the 32 diagnostic clips: worst prediction-vs-reference high-band
# flatness, plus the clip the listener flagged with "背景有电音".
PREFIXES = ['4dd287fc', '0a51806f', '6c1d2cca', '89f63feb',
            'b41cc8be', 'cb76352a', '7451dd54', 'fedb4453']


def key(row):
    return hashlib.sha256(str(Path(row['audio']).resolve()).encode()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_wave(path):
    wave, rate = sf.read(path, dtype='float32', always_2d=True)
    if rate != 24000 or wave.shape[1] != 1:
        raise ValueError(f'Expected 24 kHz mono: {path}')
    return wave[:, 0].copy()


def normalize(wave):
    rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2) + 1e-20))
    wave = wave * (10 ** (-20 / 20) / rms)
    peak = float(np.max(np.abs(wave)))
    ceiling = 10 ** (-1 / 20)
    if peak > ceiling:
        wave = wave * (ceiling / peak)
    return wave


def encode(wave):
    stream = io.BytesIO()
    sf.write(stream, normalize(wave), 24000, format='WAV', subtype='PCM_16')
    return base64.b64encode(stream.getvalue()).decode('ascii')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--answer', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=3)
    args = parser.parse_args()
    rows = read_rows(NEW / 'split/diagnostic.jsonl')
    selected = []
    for prefix in PREFIXES:
        matches = [r for r in rows if key(r).startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f'Prefix {prefix} matched {len(matches)} clips')
        selected.append(matches[0])

    rng = random.Random(args.seed)
    cards = []
    answer = {'note': 'old100k = 同数据100k；A185k = 20万步种子29；B190k 未放入本页',
              'clips': []}
    for index, row in enumerate(selected, 1):
        ident = key(row)
        waves = {
            'original': load_wave(OLD / 'score/fusion-expanded-diagnostic' / f'{ident}-original.wav'),
            'reference': load_wave(OLD / 'score/fusion-expanded-diagnostic' / f'{ident}-reference.wav'),
            'old100k': load_wave(PRED['old100k'] / f'{ident}-prediction.wav'),
            'A185k': load_wave(PRED['A185k'] / f'{ident}-prediction.wav'),
        }
        usable = min(len(w) for w in waves.values())
        waves = {k: w[:usable] for k, w in waves.items()}
        audio = {k: encode(w) for k, w in waves.items()}

        order = ['old100k', 'A185k']
        rng.shuffle(order)
        mapping = {'甲': order[0], '乙': order[1]}
        audio['甲'] = audio[mapping['甲']]
        audio['乙'] = audio[mapping['乙']]
        answer['clips'].append({'index': index, 'key': ident, 'duration_s': row['duration_s'],
                                'text': row.get('text') or '', 'mapping': mapping})

        text = html.escape(row.get('text') or '（无文字）')
        card = f'''
<section class="clip" data-key="{ident}" data-index="{index}">
  <header><span class="idx">第 {index} 句</span><span class="dur">{row['duration_s']:.1f} 秒</span></header>
  <details><summary>看文字</summary><p class="text">{text}</p></details>
  <div class="track"><div class="label">原音（参考；重点听背景有没有音乐/底噪）</div>
    <audio controls preload="none" src="data:audio/wav;base64,{audio['original']}"></audio></div>
  <div class="track"><div class="label">真实 Mel 重发声（控制项：若它没有滋滋，预测有，问题在预测 Mel）</div>
    <audio controls preload="none" src="data:audio/wav;base64,{audio['reference']}"></audio></div>
  <div class="tracks">
    <div class="track"><div class="label">预测甲</div><audio controls preload="none" src="data:audio/wav;base64,{audio['甲']}"></audio>
      <div class="rate">滋滋/底噪：
        <label><input type="radio" name="noise-{index}-甲" value="0"> 无</label>
        <label><input type="radio" name="noise-{index}-甲" value="1"> 轻</label>
        <label><input type="radio" name="noise-{index}-甲" value="2"> 明显</label>
        <label><input type="radio" name="noise-{index}-甲" value="3"> 重</label>
      </div>
    </div>
    <div class="track"><div class="label">预测乙</div><audio controls preload="none" src="data:audio/wav;base64,{audio['乙']}"></audio>
      <div class="rate">滋滋/底噪：
        <label><input type="radio" name="noise-{index}-乙" value="0"> 无</label>
        <label><input type="radio" name="noise-{index}-乙" value="1"> 轻</label>
        <label><input type="radio" name="noise-{index}-乙" value="2"> 明显</label>
        <label><input type="radio" name="noise-{index}-乙" value="3"> 重</label>
      </div>
    </div>
  </div>
  <div class="vote">哪条预测更干净/更自然？
    <label><input type="radio" name="vote-{index}" value="甲"> 甲</label>
    <label><input type="radio" name="vote-{index}" value="乙"> 乙</label>
    <label><input type="radio" name="vote-{index}" value="tie"> 差不多</label>
    <label><input type="radio" name="vote-{index}" value="bad"> 都差</label>
  </div>
  <label class="note">备注（电音、闷糊、字词、停顿）<input type="text" name="note-{index}" placeholder="可留空"></label>
</section>'''
        cards.append(card)

    key_json = json.dumps(answer, ensure_ascii=False)
    page = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三步长训｜滋滋噪声盲听 8 句</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f4f1ea;color:#1d1d1f}}
main{{max-width:900px;margin:0 auto;padding:24px}}
h1{{font-size:23px;margin:0 0 6px}} .sub{{color:#666;font-size:14px;line-height:1.65;margin:0 0 16px}}
.clip{{background:#fff;border:1px solid #ddd6c8;border-radius:12px;padding:16px;margin:14px 0}}
header{{display:flex;justify-content:space-between;margin-bottom:8px}} .idx{{font-weight:700}} .dur{{color:#777;font-size:13px}}
details{{margin:6px 0 10px}} summary{{cursor:pointer;color:#555;font-size:13px}} .text{{font-size:13px;color:#444;line-height:1.5;margin:6px 0 0;background:#faf8f3;padding:8px;border-radius:8px}}
.track{{background:#f7f4ed;border-radius:8px;padding:8px;margin:8px 0}} .label{{font-size:12px;color:#555;margin-bottom:4px;line-height:1.45}}
audio{{width:100%;height:34px}}
.tracks{{display:grid;grid-template-columns:1fr 1fr;gap:8px}} @media(max-width:700px){{.tracks{{grid-template-columns:1fr}}}}
.rate{{font-size:12px;color:#555;margin-top:6px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
.vote{{margin-top:10px;font-size:14px;display:flex;flex-wrap:wrap;gap:12px;align-items:center}}
.note{{display:block;margin-top:8px;font-size:13px;color:#555}} .note input{{width:100%;margin-top:4px;padding:7px 8px;border:1px solid #d8d0c0;border-radius:7px;font-size:13px}}
.bar{{position:sticky;bottom:0;background:rgba(244,241,234,.96);border-top:1px solid #ddd6c8;padding:12px 0;display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}}
button{{font-size:14px;padding:9px 14px;border-radius:8px;border:1px solid #c9bfae;background:#fff;cursor:pointer}}
button.primary{{background:#1d1d1f;color:#fff;border-color:#1d1d1f}}
#answer{{display:none;background:#fff;border:1px solid #ddd6c8;border-radius:12px;padding:16px;margin:16px 0}}
#answer table{{width:100%;border-collapse:collapse;font-size:13px}} #answer td,#answer th{{border-bottom:1px solid #eee;padding:6px;text-align:left}}
.small{{font-size:12px;color:#777;line-height:1.5}}
</style></head><body><main>
<h1>第三步长训｜滋滋噪声盲听（8 句）</h1>
<p class="sub">每句有四条：<b>原音</b>、<b>真实 Mel 重发声</b>、<b>预测甲</b>、<b>预测乙</b>。预测甲/乙分别是同数据 100k 与 20 万步种子 29，顺序每句随机。<br>
重点不是选“最好听”，而是听<b>背景有没有滋滋/底噪</b>：先听原音和真实 Mel 重发声，再听甲/乙。若真实 Mel 重发声没有滋滋、甲/乙有，说明问题在预测 Mel，不是原音或声码器本身。</p>
{''.join(cards)}
<div class="bar">
  <button class="primary" onclick="exportResults()">导出我的评分</button>
  <button onclick="reveal()">显示甲乙答案</button>
  <button onclick="resetAll()">清空本页</button>
  <span class="small" id="status"></span>
</div>
<div id="answer"></div>
<p class="small">答案：old100k = 同数据 45.22h 的 10 万步；A185k = 20 万步种子 29。B190k 与 A185k 很接近，本页不放，避免四条预测过多。盲听结果只代表这 8 句，不是正式验收。</p>
</main>
<script>
const KEY = {key_json};
const STORE = 't31-noise-v1';
function get(name){{return document.querySelector(`input[name="${{name}}"]:checked`)?.value || '';}}
function save(){{
  const data = {{}};
  document.querySelectorAll('section.clip').forEach(s => {{
    const i = s.dataset.index;
    data[i] = {{a:get(`noise-${{i}}-甲`), b:get(`noise-${{i}}-乙`), vote:get(`vote-${{i}}`), note:document.querySelector(`input[name="note-${{i}}"]`)?.value || ''}};
  }});
  localStorage.setItem(STORE, JSON.stringify(data));
  const n = Object.values(data).filter(x => x.a || x.b || x.vote).length;
  document.getElementById('status').textContent = `已填 ${{n}} / ${{KEY.clips.length}} 句`;
}}
function restore(){{
  let data = {{}}; try {{ data = JSON.parse(localStorage.getItem(STORE) || '{{}}'); }} catch(e) {{}}
  document.querySelectorAll('section.clip').forEach(s => {{
    const i = s.dataset.index; const d = data[i]; if (!d) return;
    for (const [name,val] of [[`noise-${{i}}-甲`,d.a],[`noise-${{i}}-乙`,d.b],[`vote-${{i}}`,d.vote]]) {{
      if (!val) continue; const r = document.querySelector(`input[name="${{name}}"][value="${{val}}"]`); if (r) r.checked = true;
    }}
    const n = document.querySelector(`input[name="note-${{i}}"]`); if (n) n.value = d.note || '';
  }});
}}
function exportResults(){{
  const data = {{exported:new Date().toISOString(), votes:[]}};
  KEY.clips.forEach(c => {{
    data.votes.push({{index:c.index, key:c.key, duration_s:c.duration_s, noise_甲:get(`noise-${{c.index}}-甲`), noise_乙:get(`noise-${{c.index}}-乙`), vote:get(`vote-${{c.index}}`), note:document.querySelector(`input[name="note-${{c.index}}"]`)?.value || ''}});
  }});
  const blob = new Blob([JSON.stringify(data,null,2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = '滋滋盲听结果.json'; a.click();
  document.getElementById('status').textContent = '已导出 滋滋盲听结果.json';
}}
function reveal(){{
  if (!confirm('现在显示甲乙对应关系？显示后仍可改选择。')) return;
  let rows = '';
  KEY.clips.forEach(c => {{
    rows += `<tr><td>${{c.index}}</td><td>${{c.duration_s.toFixed(1)}}s</td><td>甲 = ${{c.mapping.甲}}</td><td>乙 = ${{c.mapping.乙}}</td><td>${{get(`vote-${{c.index}}`) || '未选'}}</td></tr>`;
  }});
  const box = document.getElementById('answer'); box.style.display = 'block';
  box.innerHTML = `<h2 style="font-size:18px;margin:0 0 8px">甲乙答案</h2><table><thead><tr><th>#</th><th>时长</th><th>甲</th><th>乙</th><th>你的偏好</th></tr></thead><tbody>${{rows}}</tbody></table>`;
  box.scrollIntoView({{behavior:'smooth'}});
}}
function resetAll(){{
  if (!confirm('清空本页所有评分？')) return;
  document.querySelectorAll('input[type=radio]').forEach(x => x.checked = false);
  document.querySelectorAll('input[type=text]').forEach(x => x.value = '');
  localStorage.removeItem(STORE); document.getElementById('status').textContent = '';
}}
document.addEventListener('change', save); restore(); save();
</script></body></html>'''
    args.out.write_text(page, encoding='utf-8')
    args.answer.write_text(json.dumps(answer, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'clips': len(selected), 'html_bytes': args.out.stat().st_size}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
