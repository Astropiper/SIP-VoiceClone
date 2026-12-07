#!/usr/bin/env python3
"""Build a 4-clip low-vocal stage review page.

Tracks: original, real-Mel reference, old100k, A185k, B190k, A290k
(A290k is the best 300k continuation checkpoint). The page is deliberately
labelled, not blind: the user asked to compare training stages.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import html
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path('/data/wsl/语音信息合成')
NEW = ROOT / '实验/第三步后续长训-T31-001'
OLD = ROOT / '实验/第三步扩量长训-T29-001'
PREFIXES = ['0a51806f', 'cb76352a', 'fedb4453', '6c1d2cca']
TRACKS = {
    'original': (OLD / 'score/fusion-expanded-diagnostic', '原音'),
    'reference': (OLD / 'score/fusion-expanded-diagnostic', '真实 Mel 重发声'),
    'old100k': (OLD / 'score/fusion-expanded-diagnostic', '同数据 100k'),
    'A185k': (NEW / 'score/200k-natural-diagnostic', 'A185k（20万步）'),
    'B190k': (NEW / 'score/200k-natural-seed30-diagnostic', 'B190k（20万步种子30）'),
    'A290k': (NEW / 'score/300k-extendA-best-diagnostic', 'A290k（300k延伸最佳）'),
}
RATED = ['old100k', 'A185k', 'B190k', 'A290k']


def key(row):
    return hashlib.sha256(str(Path(row['audio']).resolve()).encode()).hexdigest()


def load(path):
    wave, rate = sf.read(path, dtype='float32', always_2d=True)
    if rate != 24000 or wave.shape[1] != 1:
        raise ValueError(path)
    return wave[:, 0].copy()


def normalize(wave):
    rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2) + 1e-20))
    wave = wave * (10 ** (-20 / 20) / rms)
    peak = float(np.max(np.abs(wave)))
    ceiling = 10 ** (-1 / 20)
    if peak > ceiling:
        wave = wave * (ceiling / peak)
    return wave


def audio_url(wave):
    stream = io.BytesIO()
    sf.write(stream, normalize(wave), 24000, format='WAV', subtype='PCM_16')
    return 'data:audio/wav;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--answer', type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in (NEW / 'split/diagnostic.jsonl').read_text().splitlines() if line.strip()]
    selected = []
    for prefix in PREFIXES:
        matches = [r for r in rows if key(r).startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f'{prefix}: {len(matches)} matches')
        selected.append(matches[0])

    cards = []
    answer = {'note': '阶段对比；A290k 是 300k 延伸最佳检查点（步数 290k）',
              'tracks': {name: label for name, (_, label) in TRACKS.items()},
              'clips': []}
    for index, row in enumerate(selected, 1):
        ident = key(row)
        waves = {}
        for name, (directory, _label) in TRACKS.items():
            suffix = '-original.wav' if name == 'original' else '-reference.wav' if name == 'reference' else '-prediction.wav'
            waves[name] = load(directory / f'{ident}{suffix}')
        length = min(len(w) for w in waves.values())
        urls = {name: audio_url(w[:length]) for name, w in waves.items()}
        answer['clips'].append({'index': index, 'key': ident, 'duration_s': row['duration_s'],
                                'text': row.get('text') or '', 'tracks': list(TRACKS)})

        text = html.escape(row.get('text') or '（无文字）')
        track_html = []
        for name, (_, label) in TRACKS.items():
            rating = ''
            if name in RATED:
                rating = f'''<div class="rate">滋滋/底噪：
                  <label><input type="radio" name="noise-{index}-{name}" value="0"> 无</label>
                  <label><input type="radio" name="noise-{index}-{name}" value="1"> 轻</label>
                  <label><input type="radio" name="noise-{index}-{name}" value="2"> 明显</label>
                  <label><input type="radio" name="noise-{index}-{name}" value="3"> 重</label>
                </div>'''
            track_html.append(f'''<div class="track"><div class="label">{label}</div>
              <audio controls preload="none" src="{urls[name]}"></audio>{rating}</div>''')
        cards.append(f'''<section class="clip" data-index="{index}" data-key="{ident}">
          <header><span class="idx">第 {index} 句</span><span class="dur">{row['duration_s']:.1f} 秒</span></header>
          <details><summary>看文字</summary><p>{text}</p></details>
          <p class="hint">重点听人声小、句尾和停顿处；声音大时滋滋会被掩蔽。</p>
          {''.join(track_html)}
          <div class="vote">只在这四条预测里选：
            <label><input type="radio" name="clean-{index}" value="old100k"> 100k 最干净</label>
            <label><input type="radio" name="clean-{index}" value="A185k"> A185k</label>
            <label><input type="radio" name="clean-{index}" value="B190k"> B190k</label>
            <label><input type="radio" name="clean-{index}" value="A290k"> A290k</label>
            <label><input type="radio" name="clean-{index}" value="tie"> 差不多</label>
          </div>
          <label class="note">备注<input type="text" name="note-{index}" placeholder="哪一段最明显？像电流/底噪/电音？"></label>
        </section>''')

    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>滋滋阶段对比｜4 句低人声</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;margin:0;background:#f4f1ea;color:#1d1d1f}}
main{{max-width:980px;margin:0 auto;padding:24px}}
h1{{font-size:23px;margin:0 0 8px}} .sub{{color:#666;font-size:14px;line-height:1.65;margin:0 0 16px}}
.clip{{background:#fff;border:1px solid #ddd6c8;border-radius:12px;padding:16px;margin:14px 0}}
header{{display:flex;justify-content:space-between;margin-bottom:4px}} .idx{{font-weight:700}} .dur{{color:#777;font-size:13px}}
details{{margin:4px 0}} summary{{cursor:pointer;color:#555;font-size:13px}} details p{{font-size:13px;color:#444;line-height:1.5;background:#faf8f3;padding:8px;border-radius:8px}}
.hint{{font-size:12px;color:#8a5a2b;margin:6px 0 10px}}
.track{{background:#f7f4ed;border-radius:8px;padding:8px;margin:7px 0}} .label{{font-size:12px;color:#555;margin-bottom:4px}}
audio{{width:100%;height:34px}}
.rate{{font-size:12px;color:#555;margin-top:5px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
.vote{{margin-top:10px;font-size:13px;display:flex;flex-wrap:wrap;gap:10px;align-items:center}}
.note{{display:block;margin-top:8px;font-size:13px;color:#555}} .note input{{width:100%;margin-top:4px;padding:7px 8px;border:1px solid #d8d0c0;border-radius:7px;font-size:13px}}
.bar{{position:sticky;bottom:0;background:rgba(244,241,234,.96);border-top:1px solid #ddd6c8;padding:12px 0;display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}}
button{{font-size:14px;padding:9px 14px;border-radius:8px;border:1px solid #c9bfae;background:#fff;cursor:pointer}} button.primary{{background:#1d1d1f;color:#fff;border-color:#1d1d1f}}
.small{{font-size:12px;color:#777;line-height:1.5}}
</style></head><body><main>
<h1>滋滋阶段对比｜4 句低人声</h1>
<p class="sub">这是<b>明标阶段对比</b>，不是盲听。每句有原音、真实 Mel 重发声、同数据 100k、A185k、B190k、A290k（300k 延伸最佳）。<br>
选的是“哪条预测最干净”，不是“哪条最好听”。重点听人声小、句尾、停顿；响段会把滋滋掩蔽。</p>
{''.join(cards)}
<div class="bar"><button class="primary" onclick="exportResults()">导出我的 review</button><button onclick="resetAll()">清空</button><span class="small" id="status"></span></div>
<p class="small">A290k = 300k 延伸最佳（290k）；B190k 是 20 万步种子 30。原音/真实 Mel 只作控制项，不参与“最干净”投票。</p>
</main><script>
const STORE='t31-stage-review-v1';
function get(n){{return document.querySelector(`input[name="${{n}}"]:checked`)?.value||'';}}
function save(){{
 const data={{}}; document.querySelectorAll('section.clip').forEach(s=>{{const i=s.dataset.index; const o={{}}; ['old100k','A185k','B190k','A290k'].forEach(t=>o[t]=get(`noise-${{i}}-${{t}}`)); o.clean=get(`clean-${{i}}`); o.note=document.querySelector(`input[name="note-${{i}}"]`)?.value||''; data[i]=o;}});
 localStorage.setItem(STORE,JSON.stringify(data)); const n=Object.values(data).filter(x=>x.clean||x.old100k||x.A185k||x.B190k||x.A290k).length; document.getElementById('status').textContent=`已填 ${{n}} / 4 句`;
}}
function restore(){{let data={{}};try{{data=JSON.parse(localStorage.getItem(STORE)||'{{}}')}}catch(e){{}};document.querySelectorAll('section.clip').forEach(s=>{{const i=s.dataset.index,d=data[i];if(!d)return;['old100k','A185k','B190k','A290k'].forEach(t=>{{if(d[t]){{const r=document.querySelector(`input[name="noise-${{i}}-${{t}}"][value="${{d[t]}}"]`);if(r)r.checked=true;}}}});if(d.clean){{const r=document.querySelector(`input[name="clean-${{i}}"][value="${{d.clean}}"]`);if(r)r.checked=true;}}const n=document.querySelector(`input[name="note-${{i}}"]`);if(n)n.value=d.note||'';}});}}
function exportResults(){{const data={{exported:new Date().toISOString(),clips:[]}};document.querySelectorAll('section.clip').forEach(s=>{{const i=s.dataset.index;const o={{index:+i,key:s.dataset.key}};['old100k','A185k','B190k','A290k'].forEach(t=>o[t]=get(`noise-${{i}}-${{t}}`));o.clean=get(`clean-${{i}}`);o.note=document.querySelector(`input[name="note-${{i}}"]`)?.value||'';data.clips.push(o);}});const b=new Blob([JSON.stringify(data,null,2)],{{type:'application/json'}});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='阶段对比review.json';a.click();document.getElementById('status').textContent='已导出 阶段对比review.json';}}
function resetAll(){{if(!confirm('清空本页？'))return;document.querySelectorAll('input[type=radio]').forEach(x=>x.checked=false);document.querySelectorAll('input[type=text]').forEach(x=>x.value='');localStorage.removeItem(STORE);document.getElementById('status').textContent='';}}
document.addEventListener('change',save);restore();save();
</script></body></html>'''
    args.out.write_text(page, encoding='utf-8')
    args.answer.write_text(json.dumps(answer, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'clips': len(selected), 'html_bytes': args.out.stat().st_size}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
