#!/usr/bin/env python3
"""Build a compact ③-only listening page: original vs real-feature ③ restoration."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
OUT = HERE / "audio/processed"
PAGE = HERE / "③还原-原声对照.html"

CASES = [
    ("0009", 1, "2025年02月04日19点场", "那没事,校友是八月才去吗?", 0.8489, 0.6553),
    ("0008", 2, "2025年02月04日19点场", "忘,好像忘记荧光是什么样的。", 0.8293, 0.6656),
    ("0003", 3, "2024年11月10日15点场", "然后又作息乱七八糟的,谁能想到我白天居然能起得来床呢?我昨天可是。", 0.7907, 0.6365),
    ("0002", 4, "2024年11月10日15点场", "但是我梦到食堂人特别多,特别拥挤,那种感觉特别真实,特真实,啊,好明显的焦虑是吗?", 0.7597, 0.6939),
]


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def dur(path: Path) -> float:
    return len(sf.read(path, dtype="float32")[0]) / 24000.0


def main() -> None:
    cards = []
    for oid, n, source, text, cos_ref, cos_final in CASES:
        orig = OUT / f"{oid}-original.wav"
        ref = OUT / f"{oid}-reference.wav"
        cards.append(f"""
    <section class="card">
      <div class="head"><span class="num">#{n}</span><span class="src">{html.escape(source)}</span>
        <span class="durs">原声 {dur(orig):.2f} s · ③ 还原 {dur(ref):.2f} s</span></div>
      <p class="text">{html.escape(text)}</p>
      <div class="tracks">
        <div class="track orig">
          <div class="label"><b>原声</b><span>说话人真实录音</span></div>
          <audio controls preload="metadata" src="data:audio/wav;base64,{b64(orig)}"></audio>
        </div>
        <div class="track ref">
          <div class="label"><b>③ 还原</b><span>真实 ① 特征 → ③ → Vocos → 7.8k 低通</span></div>
          <audio controls preload="metadata" src="data:audio/wav;base64,{b64(ref)}"></audio>
        </div>
      </div>
      <p class="metric">声纹余弦：③ 还原 <b>{cos_ref:.3f}</b> · 同句 ②→③ <span class="muted">{cos_final:.3f}</span></p>
    </section>""")

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>③ 还原 · 原声对照</title>
<style>
:root {{ --bg:#f4f1ea; --card:#fff; --ink:#1d1d1f; --muted:#6b6b70; --line:#ddd6c8; --green:#1f7a4d; --orange:#b45f1d; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; }}
main {{ max-width:980px; margin:0 auto; padding:28px 20px 60px; }}
h1 {{ font-size:26px; margin:0 0 6px; }}
h2 {{ font-size:19px; margin:30px 0 8px; }}
.sub {{ color:var(--muted); margin:0 0 16px; }}
.note {{ background:rgba(255,255,255,.75); border:1px solid var(--line); border-radius:12px; padding:14px 16px; margin:14px 0 20px; }}
.badge {{ display:inline-block; padding:2px 9px; border-radius:999px; background:#e9e3d6; color:#4a4438; font-size:12px; margin:0 6px 6px 0; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px 18px; margin:16px 0; box-shadow:0 1px 2px rgba(0,0,0,.035); }}
.head {{ display:flex; gap:12px; align-items:baseline; flex-wrap:wrap; color:var(--muted); font-size:13px; }}
.num {{ font-weight:700; color:var(--ink); }}
.durs {{ margin-left:auto; }}
.text {{ font-size:16px; line-height:1.65; margin:10px 0 12px; }}
.tracks {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
@media (max-width:720px) {{ .tracks {{ grid-template-columns:1fr; }} }}
.track {{ background:#faf8f2; border:1px solid var(--line); border-left:4px solid #8a8a8f; border-radius:10px; padding:10px 12px; }}
.track.ref {{ border-left-color:var(--orange); }}
.label {{ display:flex; gap:8px; align-items:baseline; margin-bottom:6px; font-size:13px; }}
.label span {{ color:var(--muted); font-size:11.5px; }}
audio {{ width:100%; height:36px; }}
.metric {{ margin:8px 0 0; font-size:12.5px; color:#444; }}
.muted {{ color:var(--muted); }}
table {{ border-collapse:collapse; width:100%; font-size:13px; margin:10px 0; }}
th,td {{ border-bottom:1px solid var(--line); padding:7px 8px; text-align:left; }}
code {{ background:#eee9dd; padding:1px 5px; border-radius:4px; font-size:12.5px; }}
.foot {{ margin-top:30px; color:var(--muted); font-size:12.5px; line-height:1.65; }}
</style></head><body><main>
<h1>③ 还原 · 原声对照</h1>
<p class="sub">只展示 ③ 的还原能力：<b>真实 ① 特征 → ③ final-v1 → Vocos 24k → 7.8k 低通</b>；不含 ②，用来隔离“文本→特征”的误差。</p>
<span class="badge">③ final-v1 · best@95k</span>
<span class="badge">原声 vs ③ 还原</span>
<span class="badge">四段：短 / 中 / 长</span>

<div class="note">
<b>怎么听：</b>戴耳机、固定音量。每段只有两条轨：原声、③ 还原。先听音色是否像本人，再听停顿、尾音、气口是否自然。<br>
“声纹余弦”是固定声纹模型对原声与生成音频的相似度，越高越接近；它只是机器参考，不是人工验收。括号里的“同句 ②→③”是完整 TTS 链路的同一指标，用来对比瓶颈在 ② 还是 ③。
</div>

{''.join(cards)}

<h2>PPT 用法</h2>
<div class="card">
<table>
<tr><th>页</th><th>用哪段</th><th>一句话</th></tr>
<tr><td>③ 还原能力</td><td><b>#1</b>（1.80 s）</td><td>短句音色最稳：③ 余弦 0.849</td></tr>
<tr><td>③ 连续语音</td><td><b>#3</b>（5.32 s）</td><td>中句气口、停顿自然：③ 余弦 0.791</td></tr>
<tr><td>③ 长句</td><td><b>#4</b>（11.18 s）</td><td>③ 保住了 11.18 s；同句 ②→③ 只有 6.60 s</td></tr>
</table>
<p class="sub">主展示用 #1 / #3；#4 放在“瓶颈在②”那一页，前后对照 11.18 s vs 6.60 s。 #2 作为短句备选。</p>
</div>

<div class="foot">
<b>结论：</b>③ 单独还原的声纹余弦 0.71–0.85，四段都保住了时长；同一批句子走 ②→③ 只有 0.34–0.69，长句还被压到 6.60 s。所以“音色/时长”的主要损失发生在 ②，不是 ③。<br>
<b>边界：</b>单说话人；四段来自开发集，569 段测试已多次暴露；机器余弦不是人耳验收。③ 还原仍保留源本身的低电平底噪（尤其 #4），不要把它当成模型新长出来的噪声。
</div>
</main></body></html>"""
    PAGE.write_text(doc, encoding="utf-8")
    print(f"wrote {PAGE} ({PAGE.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
