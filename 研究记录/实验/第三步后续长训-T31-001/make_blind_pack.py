#!/usr/bin/env python3
"""Build a self-contained blind listening page from the 32 diagnostic clips.

Tracks: original + three predictions (old same-data 100k, A 185k, B 190k),
randomised to A/B/C per clip. The answer key is embedded only in the page's
JavaScript and is revealed after the listener clicks the answer button.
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
ARMS = {
    'old100k': OLD / 'score/fusion-expanded-diagnostic',
    'A185k': NEW / 'score/200k-natural-diagnostic',
    'B190k': NEW / 'score/200k-natural-seed30-diagnostic',
}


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
    # -20 dBFS RMS with -1 dBFS peak ceiling; same convention as earlier packs.
    rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2) + 1e-20))
    target = 10 ** (-20 / 20)
    wave = wave * (target / rms)
    peak = float(np.max(np.abs(wave)))
    ceiling = 10 ** (-1 / 20)
    if peak > ceiling:
        wave = wave * (ceiling / peak)
    return wave


def encode(wave):
    wave = normalize(wave)
    stream = io.BytesIO()
    sf.write(stream, wave, 24000, format='WAV', subtype='PCM_16')
    return base64.b64encode(stream.getvalue()).decode('ascii')


def clip_score(row, metrics_a, metrics_b):
    a = metrics_a.get(key(row), {})
    b = metrics_b.get(key(row), {})
    l1 = ((a.get('mel_l1') or 0) + (b.get('mel_l1') or 0)) / 2
    band = a.get('audio_stats', {}).get('prediction', {}).get('band_props', {}).get('2000-4000')
    ref = a.get('audio_stats', {}).get('reference', {}).get('band_props', {}).get('2000-4000')
    band_db = 10 * np.log10(max(band, 1e-20) / max(ref, 1e-20)) if band and ref else 0
    pause = a.get('audio_stats', {}).get('prediction', {}).get('pause_rel_db')
    pause_ref = a.get('audio_stats', {}).get('reference', {}).get('pause_rel_db')
    pause_delta = pause - pause_ref if pause is not None and pause_ref is not None else 0
    return {'l1': l1, 'band_db': float(band_db), 'pause_delta': float(pause_delta)}


def choose(rows, metrics_a, metrics_b, per_bin, rng):
    bins = [(0, 1, 3), (1, 3, 5), (2, 5, 8), (3, 8, 13)]
    chosen = []
    for b, lo, hi in bins:
        part = [r for r in rows if lo <= r['duration_s'] < hi]
        scored = [(clip_score(r, metrics_a, metrics_b), r) for r in part]
        picks = []
        picks += [r for _, r in sorted(scored, key=lambda x: -x[0]['l1'])[:2]]
        picks += [r for _, r in sorted(scored, key=lambda x: x[0]['band_db'])[:2]]
        picks += [r for _, r in sorted(scored, key=lambda x: x[0]['pause_delta'])[:2]]
        # fill to quota with a shuffled remainder
        remaining = [r for _, r in scored if r not in picks]
        rng.shuffle(remaining)
        picks += remaining[:max(0, per_bin - len(picks))]
        seen = set()
        unique = []
        for r in picks:
            k = key(r)
            if k not in seen:
                seen.add(k)
                unique.append(r)
        for r in remaining:
            if len(unique) >= per_bin:
                break
            k = key(r)
            if k not in seen:
                seen.add(k)
                unique.append(r)
        chosen.extend(unique[:per_bin])
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--answer', type=Path, required=True)
    parser.add_argument('--per-bin', type=int, default=6)
    parser.add_argument('--seed', type=int, default=31)
    args = parser.parse_args()

    rows = read_rows(NEW / 'split/diagnostic.jsonl')
    metrics_a = {r['key']: r for r in json.loads((ARMS['A185k'] / 'metrics.json').read_text())}
    metrics_b = {r['key']: r for r in json.loads((ARMS['B190k'] / 'metrics.json').read_text())}
    rng = random.Random(args.seed)
    selected = choose(rows, metrics_a, metrics_b, args.per_bin, rng)

    cards = []
    answer = {'note': 'old100k = 同数据100k；A185k = 种子29；B190k = 种子30',
              'clips': []}
    for index, row in enumerate(selected, 1):
        ident = key(row)
        tracks = {}
        paths = {'original': ARMS['old100k'] / f'{ident}-original.wav'}
        for role, arm in ARMS.items():
            paths[role] = arm / f'{ident}-prediction.wav'
        waves = {role: load_wave(path) for role, path in paths.items()}
        usable = min(len(w) for w in waves.values())
        waves = {role: w[:usable] for role, w in waves.items()}
        encoded = {role: encode(w) for role, w in waves.items()}
        order = ['old100k', 'A185k', 'B190k']
        rng.shuffle(order)
        labels = ['A', 'B', 'C']
        mapping = {label: role for label, role in zip(labels, order)}
        answer['clips'].append({'index': index, 'key': ident, 'duration_s': row['duration_s'],
                                'text': row.get('text') or '', 'mapping': mapping})
        audio = {label: encoded[role] for label, role in mapping.items()}
        audio['original'] = encoded['original']
        text = html.escape(row.get('text') or '（无文字）')
        card = f'''
<section class="clip" data-key="{ident}" data-index="{index}">
  <header><span class="idx">第 {index} 句</span><span class="dur">{row['duration_s']:.1f} 秒</span></header>
  <details><summary>看文字</summary><p class="text">{text}</p></details>
  <div class="orig"><div class="label">原音（参考，不参与投票）</div><audio controls preload="none" src="data:audio/wav;base64,{audio['original']}"></audio></div>
  <div class="tracks">
'''
        for label in labels:
            card += f'''    <div class="track"><div class="label">音频 {label}</div><audio controls preload="none" src="data:audio/wav;base64,{audio[label]}"></audio></div>\n'''
        card += f'''  </div>
  <div class="vote">哪一条最自然？
    <label><input type="radio" name="vote-{index}" value="A"> A</label>
    <label><input type="radio" name="vote-{index}" value="B"> B</label>
    <label><input type="radio" name="vote-{index}" value="C"> C</label>
    <label><input type="radio" name="vote-{index}" value="tie"> 差不多</label>
    <label><input type="radio" name="vote-{index}" value="bad"> 都差</label>
  </div>
  <label class="note">问题/备注（电音、闷糊、字词、停顿）<input type="text" name="note-{index}" placeholder="可留空"></label>
</section>'''
        cards.append(card)

    key_json = json.dumps(answer, ensure_ascii=False)
    page = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第三步长训盲听</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f4f1ea;color:#1d1d1f}}
main{{max-width:980px;margin:0 auto;padding:24px}}
h1{{font-size:24px;margin:0 0 6px}}
.sub{{color:#666;font-size:14px;line-height:1.6;margin:0 0 18px}}
.clip{{background:#fff;border:1px solid #ddd6c8;border-radius:12px;padding:16px;margin:14px 0;box-shadow:0 1px 2px rgba(0,0,0,.04)}}
header{{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px}}
.idx{{font-weight:700}} .dur{{color:#777;font-size:13px}}
details{{margin:6px 0 10px}} summary{{cursor:pointer;color:#555;font-size:13px}}
.text{{font-size:13px;color:#444;line-height:1.5;margin:6px 0 0;background:#faf8f3;padding:8px;border-radius:8px}}
.orig{{background:#f7f4ed;border-radius:8px;padding:8px;margin:8px 0}}
.tracks{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}}
@media(max-width:760px){{.tracks{{grid-template-columns:1fr}}}}
.track{{background:#f7f4ed;border-radius:8px;padding:8px}}
.label{{font-size:12px;color:#666;margin-bottom:4px}}
audio{{width:100%;height:34px}}
.vote{{margin-top:10px;font-size:14px;display:flex;flex-wrap:wrap;gap:12px;align-items:center}}
.note{{display:block;margin-top:8px;font-size:13px;color:#555}}
.note input{{width:100%;margin-top:4px;padding:7px 8px;border:1px solid #d8d0c0;border-radius:7px;font-size:13px}}
.bar{{position:sticky;bottom:0;background:rgba(244,241,234,.96);border-top:1px solid #ddd6c8;padding:12px 0;display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}}
button{{font-size:14px;padding:9px 14px;border-radius:8px;border:1px solid #c9bfae;background:#fff;cursor:pointer}}
button.primary{{background:#1d1d1f;color:#fff;border-color:#1d1d1f}}
#answer{{display:none;background:#fff;border:1px solid #ddd6c8;border-radius:12px;padding:16px;margin:16px 0}}
#answer table{{width:100%;border-collapse:collapse;font-size:13px}} #answer td,#answer th{{border-bottom:1px solid #eee;padding:6px;text-align:left}}
.small{{font-size:12px;color:#777;line-height:1.5}}
</style></head><body><main>
<h1>第三步长训盲听</h1>
<p class="sub">每句先听原音，再听三条随机编号的音频 A/B/C。三条分别来自：同数据 100k、20 万步种子 29、20 万步种子 30；顺序每句随机，页面不显示对应关系。<br>
先独立选择，全部听完后点“导出我的选择”，再点“显示答案”。不要先看答案。建议用同一副耳机、固定音量。</p>
{''.join(cards)}
<div class="bar">
  <button class="primary" onclick="exportResults()">导出我的选择</button>
  <button onclick="reveal()">显示答案</button>
  <button onclick="resetAll()">清空本页选择</button>
  <span class="small" id="status"></span>
</div>
<div id="answer"></div>
<p class="small">答案：同数据 100k = 45.22h 训练的 10 万步权重；A185k = 种子 29 最佳 185k；B190k = 种子 30 最佳 190k。盲听结果只代表这套测试句，不是正式验收。</p>
</main>
<script>
const KEY = {key_json};
const STORE = 't31-blind-v1';
function get(i){{return document.querySelector(`input[name="vote-${{i}}"]:checked`)?.value || '';}}
function note(i){{return document.querySelector(`input[name="note-${{i}}"]`)?.value || '';}}
function save(){{
  const data = {{}};
  document.querySelectorAll('section.clip').forEach(s => {{
    const i = s.dataset.index;
    data[i] = {{vote:get(i), note:note(i)}};
  }});
  localStorage.setItem(STORE, JSON.stringify(data));
  const n = Object.values(data).filter(x => x.vote).length;
  document.getElementById('status').textContent = `已选 ${{n}} / ${{KEY.clips.length}} 句`;
}}
function restore(){{
  let data = {{}}; try {{ data = JSON.parse(localStorage.getItem(STORE) || '{{}}'); }} catch(e) {{}}
  document.querySelectorAll('section.clip').forEach(s => {{
    const i = s.dataset.index;
    if (!data[i]) return;
    const r = document.querySelector(`input[name="vote-${{i}}"][value="${{data[i].vote}}"]`);
    if (r) r.checked = true;
    const n = document.querySelector(`input[name="note-${{i}}"]`); if (n) n.value = data[i].note || '';
  }});
}}
function exportResults(){{
  const data = {{exported:new Date().toISOString(), votes:[]}};
  KEY.clips.forEach(c => {{
    data.votes.push({{index:c.index, key:c.key, duration_s:c.duration_s, vote:get(c.index), note:note(c.index)}});
  }});
  const blob = new Blob([JSON.stringify(data,null,2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = '盲听结果.json'; a.click();
  document.getElementById('status').textContent = '已导出 盲听结果.json';
}}
function reveal(){{
  if (!confirm('确定现在显示答案？显示后就不要再改选择。')) return;
  let rows = '';
  KEY.clips.forEach(c => {{
    const m = c.mapping;
    rows += `<tr><td>${{c.index}}</td><td>${{c.duration_s.toFixed(1)}}s</td><td>A = ${{m.A}}</td><td>B = ${{m.B}}</td><td>C = ${{m.C}}</td><td>${{get(c.index) || '未选'}}</td></tr>`;
  }});
  document.getElementById('answer').style.display = 'block';
  document.getElementById('answer').innerHTML = `<h2 style="font-size:18px;margin:0 0 8px">答案</h2>
  <p class="small">old100k = 同数据 45.22h 的 10 万步；A185k = 种子 29；B190k = 种子 30。</p>
  <table><thead><tr><th>#</th><th>时长</th><th>A</th><th>B</th><th>C</th><th>你的选择</th></tr></thead><tbody>${{rows}}</tbody></table>`;
  document.getElementById('answer').scrollIntoView({{behavior:'smooth'}});
}}
function resetAll(){{
  if (!confirm('清空本页所有选择和备注？')) return;
  document.querySelectorAll('input[type=radio]').forEach(x => x.checked = false);
  document.querySelectorAll('input[type=text]').forEach(x => x.value = '');
  localStorage.removeItem(STORE); document.getElementById('status').textContent = '';
}}
document.addEventListener('change', save);
restore(); save();
</script></body></html>'''
    args.out.write_text(page, encoding='utf-8')
    args.answer.write_text(json.dumps(answer, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'clips': len(selected), 'html_bytes': args.out.stat().st_size,
                      'html': str(args.out), 'answer': str(args.answer)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
