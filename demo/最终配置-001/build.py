#!/usr/bin/env python3
"""Build a self-contained listening page for the frozen TTS configuration.

Tracks for the nine real utterances:
  original  : aligned source recording
  reference : real HuBERT layer-12 features -> ③ final -> Vocos -> 7.8 kHz low-pass
  final     : text -> ② expanded-12000 -> ③ final -> Vocos -> 7.8 kHz low-pass

The seven long prompts have only the final track (text-only prompts, no source).
"""
from __future__ import annotations

import base64
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "研究记录/实验/第三步-23噪声-task33-001/code"))
from wave_lowpass import lowpass  # noqa: E402

TARGET_ACTIVE_RMS = 0.10
PEAK_CAP = 0.95
WIN = 480  # 20 ms at 24 kHz

# index, source, text, original, final, reference
CASES = [
    (4, "2024年12月07日14点场", "吓我一跳,什么声音?", "0004", "1972a9e69a1a7da4"),
    (6, "2024年12月07日14点场", "送点那个人气票啊!", "0006", "211bd3e4713d5ee4"),
    (9, "2025年02月04日19点场", "那没事,校友是八月才去吗?", "0009", "955683476619be66"),
    (8, "2025年02月04日19点场", "忘,好像忘记荧光是什么样的。", "0008", "888ab8ee4bc717f1"),
    (7, "2025年02月04日19点场", "很黑的地方,好像没有夜光啊。", "0007", "7769ff36c4b05fbc"),
    (5, "2024年12月07日14点场", "我一会儿差不多六点多我就下播了呢。", "0005", "f78116cfb5026861"),
    (1, "2024年11月05日10点场", "然后呢?这班里面的一对情侣就纹身了。", "0001", "cac23e0bc0f39c87"),
    (3, "2024年11月10日15点场", "然后又作息乱七八糟的,谁能想到我白天居然能起得来床呢?我昨天可是。", "0003", "a5fc851081f4003b"),
    (2, "2024年11月10日15点场", "但是我梦到食堂人特别多,特别拥挤,那种感觉特别真实,特真实,啊,好明显的焦虑是吗?", "0002", "ac027f5198b56c5f"),
]

LONG = [
    ("dev-long-01", 80, "今天我们继续谈上次留下的问题。先把要讲的内容整理清楚，再决定录音应该怎么做。文字看起来很简单，真正读出来才会发现哪里不顺。等每一段都改好以后，大家再从头听一遍。"),
    ("dev-long-02", 78, "下午的会议开了很久，大家讨论了不少细节。有人担心时间太紧，有人觉得材料还没有准备好。我把这些问题记在本子上。回家以后再逐条检查，争取明天给出一个合适的方案。"),
    ("dev-long-03", 80, "昨天我去了一趟书店，本来只想随便看看。店里人不多，我坐在角落读了很久。直到外面天色渐暗，才发现自己已经在那里待了一个下午。我买下那本书，心里想着回去还要继续读。"),
    ("dev-long-04", 71, "周末我们把房间重新整理了一遍。旧书放回书架，衣服叠整齐放进柜子里。窗户擦干净以后，屋里一下子亮了很多。下午朋友来做客，我们坐在客厅里喝茶聊天。"),
    ("dev-long-05", 77, "早晨的公园很安静，只有一些人在散步。我沿着湖边慢慢走，看见水中有几只小鸭子。太阳升起来以后，人渐渐多了起来。我们在长椅上休息了一会儿，然后一起回家吃早饭。"),
    ("dev-long-06", 83, "这次活动的安排和以前不太一样。上午先请老师介绍基本情况，然后由各组提出自己的问题。下午把讨论结果汇总，再挑出需要继续解决的部分。希望大家不要着急，认真把每个环节做好。"),
    ("dev-long-07", 79, "天气预报说今天可能会下雨，我出门时带了一把伞。走到车站才发现，天空已经慢慢放晴。回来的路上有人问我为什么还拿着伞。我笑着说，带了不用，总比需要的时候没有要好。"),
]

SRC_FINAL = Path("/tmp/demo-pull/score-final-lp78/audio")
SRC_REF = Path("/tmp/demo-pull/diag9/audio")
OUT = HERE / "audio/processed"
OUT.mkdir(parents=True, exist_ok=True)


def active_rms(x: np.ndarray) -> float:
    n = len(x) // WIN
    if n == 0:
        return float(np.sqrt(np.mean(x ** 2) + 1e-20))
    frames = x[: n * WIN].reshape(n, WIN)
    r = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-20)
    sel = r >= max(float(np.percentile(r, 30)), 1e-4)
    return float(np.sqrt(np.mean(frames[sel] ** 2) + 1e-20))


def normalize(x: np.ndarray) -> np.ndarray:
    rms = active_rms(x)
    peak = float(np.abs(x).max()) if len(x) else 0.0
    gain = TARGET_ACTIVE_RMS / max(rms, 1e-6)
    if peak > 0:
        gain = min(gain, PEAK_CAP / peak)
    return (x * gain).astype(np.float32)


def load(path: Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    assert sr == 24000, (path, sr)
    return np.asarray(x, dtype=np.float32)


def write(path: Path, x: np.ndarray) -> None:
    sf.write(path, x, 24000, subtype="PCM_16")


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def role_meta(role: str) -> tuple[str, str]:
    return {
        "original": ("原音", "说话人真实录音，作为参照"),
        "reference": ("③ 上限", "真实 ① 特征 → ③，不是交付链路"),
        "final": ("最终配置", "文字 → ② → ③ → 7.8 kHz 低通"),
    }[role]


def main() -> None:
    cases = []
    for index, source, text, oid, refid in CASES:
        orig = load(HERE / f"audio/original/{oid}.wav")
        ref = load(SRC_REF / f"{refid}-ref.wav")
        fin = load(SRC_FINAL / f"{oid}.wav")
        ref = lowpass(ref, cutoff=7800.0)
        if len(ref) > len(orig):
            ref = ref[: len(orig)]
        if len(orig) > len(ref):
            orig = orig[: len(ref)]
        tracks = {"original": normalize(orig), "reference": normalize(ref), "final": normalize(fin)}
        for role, wave in tracks.items():
            write(OUT / f"{oid}-{role}.wav", wave)
        order = ["original", "reference", "final"]
        cases.append({
            "oid": oid,
            "index": index,
            "source": source,
            "text": text,
            "order": order,
            "tracks": {r: {
                "wav": OUT / f"{oid}-{r}.wav",
                "duration": len(tracks[r]) / 24000.0,
                "active_rms": active_rms(tracks[r]),
                "peak": float(np.abs(tracks[r]).max()),
            } for r in tracks},
        })
    long_rows = []
    for lid, chars, text in LONG:
        fin = normalize(load(SRC_FINAL / f"{lid}.wav"))
        write(OUT / f"{lid}-final.wav", fin)
        long_rows.append({
            "id": lid, "chars": chars, "text": text,
            "wav": OUT / f"{lid}-final.wav",
            "duration": len(fin) / 24000.0,
            "active_rms": active_rms(fin),
            "peak": float(np.abs(fin).max()),
        })

    # ---------- HTML ----------
    parts = []
    for n, c in enumerate(cases, 1):
        tr = []
        for pos, role in enumerate(c["order"], 1):
            real, tip = role_meta(role)
            t = c["tracks"][role]
            tr.append(f"""
        <div class="track {role}" data-role="{role}">
          <div class="label">
            <span class="role"><span class="real">{html.escape(real)}</span><span class="blind">轨 {pos}</span></span>
            <span class="dur">{t['duration']:.2f} s</span>
          </div>
          <audio controls preload="metadata" src="data:audio/wav;base64,{b64(t['wav'])}"></audio>
          <p class="tip">{html.escape(tip)}</p>
        </div>""")
        parts.append(f"""
    <section class="card case" id="case-{c['oid']}" data-case="{c['oid']}">
      <div class="case-head"><span class="num">#{n}</span><span class="src">{html.escape(c['source'])}</span>
        <span class="durs">原音 {c['tracks']['original']['duration']:.2f} s · 最终 {c['tracks']['final']['duration']:.2f} s</span></div>
      <p class="text">{html.escape(c['text'])}</p>
      <div class="tracks">{''.join(tr)}</div>
    </section>""")

    long_parts = []
    rec = {"dev-long-02", "dev-long-04", "dev-long-06"}
    for n, r in enumerate(long_rows, 1):
        badge = '<span class="rec">推荐</span>' if r["id"] in rec else ''
        long_parts.append(f"""
    <section class="card long" id="long-{r['id']}">
      <div class="case-head"><span class="num">L{n}</span><span class="src">{r['chars']} 字 · {r['duration']:.2f} s</span>{badge}</div>
      <p class="text">{html.escape(r['text'])}</p>
      <audio controls preload="metadata" src="data:audio/wav;base64,{b64(r['wav'])}"></audio>
      <p class="tip">纯文字长段，无原音；0–8 kHz 停顿底噪是已知问题，听完整性即可。</p>
    </section>""")

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>最终交付配置 · 完整句人工试听</title>
<style>
:root {{ --bg:#f4f1ea; --card:#fff; --ink:#1d1d1f; --muted:#6b6b70; --line:#ddd6c8; --green:#1f7a4d; --blue:#2f6fb3; --gray:#8a8a8f; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; }}
main {{ max-width:1040px; margin:0 auto; padding:28px 20px 60px; }}
h1 {{ font-size:26px; margin:0 0 6px; letter-spacing:.01em; }}
h2 {{ font-size:19px; margin:34px 0 10px; }}
.sub {{ color:var(--muted); margin:0 0 16px; }}
.badge {{ display:inline-block; padding:2px 9px; border-radius:999px; background:#e9e3d6; color:#4a4438; font-size:12px; margin:0 6px 6px 0; }}
.note-box {{ background:rgba(255,255,255,.72); border:1px solid var(--line); border-radius:12px; padding:14px 16px; margin:16px 0 22px; }}
.note-box b {{ color:#111; }}
.bar {{ display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin:14px 0; }}
button {{ font-size:14px; padding:8px 14px; border-radius:8px; border:1px solid #c9bfae; background:#fff; cursor:pointer; }}
button:hover {{ background:#faf7f0; }}
button.primary {{ background:#1d1d1f; color:#fff; border-color:#1d1d1f; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px 18px; margin:16px 0; box-shadow:0 1px 2px rgba(0,0,0,.035); }}
.case-head {{ display:flex; gap:12px; align-items:baseline; flex-wrap:wrap; color:var(--muted); font-size:13px; }}
.num {{ font-weight:700; color:var(--ink); }}
.durs {{ margin-left:auto; }}
.text {{ font-size:16px; line-height:1.65; margin:10px 0 12px; }}
.tracks {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; }}
@media (max-width:820px) {{ .tracks {{ grid-template-columns:1fr; }} }}
.track {{ background:#faf8f2; border:1px solid var(--line); border-left:4px solid var(--gray); border-radius:10px; padding:10px 12px; }}
.track.reference {{ border-left-color:var(--blue); }}
.track.final {{ border-left-color:var(--green); }}
.label {{ display:flex; gap:8px; align-items:baseline; margin-bottom:6px; font-size:13px; }}
.role {{ font-weight:600; }}
.dur {{ margin-left:auto; color:var(--muted); font-size:12px; }}
.tip {{ margin:6px 0 0; color:var(--muted); font-size:11.5px; line-height:1.45; }}
audio {{ width:100%; height:36px; }}
.blind .track .real {{ display:none; }}
.blind .track .blind {{ display:inline; }}
.track .blind {{ display:none; }}
.blind .track {{ border-left-color:#c9c9ce !important; }}
.blind .dur, .blind .tip, .blind .durs {{ visibility:hidden; }}
.long audio {{ margin-top:6px; }}
.legend {{ font-size:12.5px; color:var(--muted); margin:10px 0 0; }}
.rec {{ display:inline-block; padding:1px 8px; border-radius:999px; background:#1f7a4d; color:#fff; font-size:11px; }}
.quick {{ font-size:14px; margin:12px 0 4px; }}
.quick a {{ color:#1f6feb; text-decoration:none; }}
.quick a:hover {{ text-decoration:underline; }}
section.card {{ scroll-margin-top:16px; }}
.foot {{ margin-top:34px; color:var(--muted); font-size:12.5px; line-height:1.65; }}
table {{ border-collapse:collapse; width:100%; font-size:13px; margin:10px 0; }}
th,td {{ border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; }}
code {{ background:#eee9dd; padding:1px 5px; border-radius:4px; font-size:12.5px; }}
</style></head><body><main>
<h1>最终交付配置 · 完整句人工试听</h1>
<p class="sub">① 中文 HuBERT-base（第 12 层）→ ② <code>expanded-12000</code> → ③ <code>final-v1</code> → Vocos 24 kHz → 7.8 kHz 低通</p>
<span class="badge">② 7,941 行 · 12k 步 · 768 维</span>
<span class="badge">③ 256 宽 × 6 层 · best@95k</span>
<span class="badge">单说话人 · 开发集</span>

<div class="note-box">
<b>怎么听：</b>建议戴耳机、固定音量。每段有三条轨：原音、③ 上限、最终配置。<br>
<b>③ 上限</b> 是“把真实 ① 特征直接喂给 ③”，用来隔离 ② 的误差；它不是交付链路。<b>最终配置</b> 才是“只给文字”的实际系统输出。<br>
“原音 / 最终”的时长可能不同，这是②的时长预测误差，不是播放器问题。先听完整句，再判断读字、音色、停顿和底噪。
</div>

<div class="quick"><b>快速试听：</b>
<a href="#case-0001">短句 3.99 s</a> ·
<a href="#case-0003">中句 5.32 s</a> ·
<a href="#long-dev-long-03">长段 13.05 s</a> ·
<a href="#case-0002">限制：11.18 → 6.60 s</a> ·
<a href="③还原-原声对照.html">③ 还原对照（只原声 + ③）</a>
</div>

<div class="bar">
  <button id="blind" class="primary">盲听模式（隐藏标签）</button>
  <span class="legend">顺序固定为“原音 → ③ 上限 → 最终配置”；盲听模式只隐藏标签与时长，再点一次恢复。</span>
</div>

<h2>一、九段真实录音（完整句，1.5–11.2 秒）</h2>
<p class="sub">按原音时长从短到长排列。每段都是完整话轮，没有切字。</p>
{''.join(parts)}

<h2>二、七段长文本（纯文字生成，完整段落）</h2>
<p class="sub">64–86 字的完整段落，只有最终配置一条轨；没有原音，不能用来判字错。长段有 5–7 个句间停顿，0–8 kHz 停顿底噪会比短句更明显；这一段只用来看完整性，不作为音质/降噪演示。</p>
{''.join(long_parts)}

<h2>三、PPT 建议用法</h2>
<div class="card">
<table>
<tr><th>页</th><th>用哪段</th><th>一句话</th></tr>
<tr><td>系统总览</td><td><b>#7</b>（3.99 s）</td><td>短句：读字、音色、自然度</td></tr>
<tr><td>完整句效果</td><td><b>#8</b>（5.32 s）</td><td>中长句：连续语音、停顿</td></tr>
<tr><td>完整段落</td><td><b>L6</b>（83 字，13.69 s）</td><td>长段不崩、能完整读完；L4/L2 备选</td></tr>
<tr><td>限制与下一步</td><td><b>#9</b>（11.18 s → 6.60 s）</td><td>长句时长压缩、0–8 kHz 停顿底噪仍在</td></tr>
</table>
<p class="legend">建议每页只放“原音 + 最终配置”两条轨；③ 上限放在备份页，回答“上限在哪里”。</p>
</div>

<div class="foot">
<b>边界：</b>单说话人；九段与 33 题为开发集，569 段测试已多次暴露，只能作固定历史参考；机器 ASR/声纹不是人工验收。不要把“背景噪声已解决”写进报告：&gt;8 kHz 嘶声可被 7.8 kHz 低通压掉，0–8 kHz 停顿底噪仍在，需要在 ② 侧加 silence/pause 目标。<br>
<b>权重：</b>② <code>第二步大数据探索-T28-001/runs/expanded-12000/text-12000.pt</code>；③ <code>第三步扩量长训-T29-001/runs/final-v1/best.pt</code>；Vocos <code>charactr/vocos-mel-24khz</code>。<br>
<b>生成：</b>2026-12-08，来自 <code>score-final-lp78</code>（②→③→低通）与 <code>diag9</code>（真实特征→③），原音来自 <code>整句续练对照-001</code>。所有轨按有效语音 RMS 归一到同一响度，峰值上限 0.95。
</div>

<script>
const body = document.body;
document.getElementById('blind').addEventListener('click', () => {{
  body.classList.toggle('blind');
  document.getElementById('blind').textContent = body.classList.contains('blind') ? '显示标签' : '盲听模式（隐藏标签）';
}});
</script>
</main></body></html>"""
    out = HERE / "最终配置-完整句试听.html"
    out.write_text(doc, encoding="utf-8")
    meta = {
        "cases": [{k: (str(v) if isinstance(v, Path) else v) for k, v in c.items() if k != "tracks"} |
                  {"tracks": {r: {kk: (str(vv) if isinstance(vv, Path) else vv) for kk, vv in t.items()} for r, t in c["tracks"].items()}}
                  for c in cases],
        "long": [{k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()} for r in long_rows],
        "page": str(out),
        "bytes": out.stat().st_size,
    }
    (HERE / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
