#!/usr/bin/env python3
"""Build a self-contained local listening page from listen-manifest.json.

Audio is loudness-matched with a linear gain (RMS target -20 dBFS, peak <= -1
dBFS), transcoded to mono MP3 80 kbps, embedded as data URIs, and played through
one shared <audio> element. The single-file page opens with a double click; no
server, no sidecar files, and no 150 media elements competing for the decoder.
"""
from __future__ import annotations

import base64
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "listen-manifest.json"
AUDIO_ROOT = Path("/tmp/listen-audio/render/full")
CACHE = Path("/tmp/listen-mp3-80")
OUT = ROOT / "听音-本地.html"

TRACK_LABELS = {
    "original": "原音 16 kHz",
    "reference": "真实频谱重发声 24 kHz",
    "old": "旧版 24,000 步",
    "prediction": "新版 26,000 步",
}
TRACK_ORDER = ("original", "reference", "old", "prediction")
TRACK_SR = {"original": 16000, "reference": 24000, "old": 24000, "prediction": 24000}


def run_ffmpeg(args: list[str]) -> str:
    proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(args)}\n{proc.stdout[-2000:]}")
    return proc.stdout


def levels(path: Path) -> tuple[float, float]:
    out = run_ffmpeg(["ffmpeg", "-hide_banner", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"])
    mean = re.search(r"mean_volume:\s*(-?[\d.]+) dB", out)
    peak = re.search(r"max_volume:\s*(-?[\d.]+) dB", out)
    if not mean or not peak:
        raise RuntimeError(f"could not read levels from {path}")
    return float(mean.group(1)), float(peak.group(1))


def make_mp3(job: tuple[str, str, str]) -> tuple[str, str]:
    split, clip_id, track = job
    src = AUDIO_ROOT / split / f"{clip_id}-{track}.wav"
    dst = CACHE / split / f"{clip_id}-{track}.mp3"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        mean, peak = levels(src)
        gain = -20.0 - mean
        if peak + gain > -1.0:
            gain = -1.0 - peak
        run_ffmpeg([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
            "-af", f"volume={gain:.2f}dB", "-ac", "1", "-ar", str(TRACK_SR[track]),
            "-codec:a", "libmp3lame", "-b:a", "80k", "-map_metadata", "-1", str(dst),
        ])
    key = f"{split}|{clip_id}|{track}"
    return key, base64.b64encode(dst.read_bytes()).decode("ascii")


def pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def signed(value: float | None, digits: int = 2, unit: str = "") -> str:
    return "—" if value is None else f"{value:+.{digits}f}{unit}"


def badge(label: str, value: str, tone: str = "") -> str:
    return f'<span class="badge {tone}"><span class="badge-label">{label}</span>{value}</span>'


def card(item: dict, extra_class: str = "") -> str:
    split = item["split"]
    split_label = {"train": "训练", "valid": "验证", "test": "测试"}[split]
    ratio = item.get("variation_ratio")
    tone_ratio = "good" if ratio is not None and ratio >= 0.88 else ("bad" if ratio is not None and ratio < 0.78 else "")
    mid = item.get("mid_db")
    tone_mid = "bad" if mid is not None and mid < -2.0 else ""
    hf = item.get("hf_db")
    tone_hf = "bad" if hf is not None and hf > 3.0 else ""
    delta = item.get("delta")
    tone_delta = "good" if delta is not None and delta <= -0.02 else ("bad" if delta is not None and delta >= 0.02 else "")
    clip = f"{split}|{item['id']}"
    buttons = []
    for track in TRACK_ORDER:
        buttons.append(
            f'<button class="track-btn" data-key="{clip}|{track}" data-clip="{item["id"][:8]}" '
            f'onclick="playKey(this)">{TRACK_LABELS[track]}</button>'
        )
    metrics = "".join([
        badge("旧版 Mel L1", f"{item['old_l1']:.3f}"),
        badge("新版 Mel L1", f"{item['new_l1']:.3f}"),
        badge("Δ 新−旧", signed(delta, 4), tone_delta),
        badge("短时变化 / 真实", pct(ratio), tone_ratio),
        badge("2–4 kHz / 真实", signed(mid, 2, " dB"), tone_mid),
        badge("4–8 kHz / 真实", signed(hf, 2, " dB"), tone_hf),
        badge("0–300 Hz / 真实", signed(item.get("low_db"), 2, " dB")),
    ])
    return f"""
      <article class="card {extra_class}" data-split="{split}">
        <header>
          <div>
            <span class="pill">{split_label}</span>
            <span class="clip-id">{item['id'][:8]}</span>
            <span class="muted">{item['duration_s']:.2f} s · {item['source']}</span>
          </div>
          <button class="seq" onclick="playSequential(this)">顺序播放四轨</button>
        </header>
        <p class="text">{item['text']}</p>
        <div class="metrics">{metrics}</div>
        <div class="tracks">{''.join(buttons)}</div>
        <p class="hint">短时变化 = 预测轨与真实频谱重发声在相邻帧（约 21 ms）上的频谱形状变化之比；100% 表示细节量相同，越低越“抹平”。2–4 kHz、4–8 kHz、0–300 Hz 为相对真实频谱的频带占比差（dB）。</p>
      </article>"""


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    items = manifest["items"]
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(item["split"], item["id"], track) for item in items for track in TRACK_ORDER]
    print(f"transcoding {len(jobs)} tracks", flush=True)
    audio: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (key, data) in enumerate(pool.map(make_mp3, jobs), 1):
            audio[key] = data
            if i % 24 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)

    by_key = {(i["split"], i["id"]): i for i in items}
    test = [i for i in items if i["split"] == "test"]
    valid = [i for i in items if i["split"] == "valid"]
    train = [i for i in items if i["split"] == "train"]

    order = manifest.get("test_selection", [])
    def rank(item: dict) -> int:
        short = item["id"][:8]
        return order.index(short) if short in order else 999
    test.sort(key=rank)
    groups = {
        "抹平最重（短时变化最低）": [i for i in test if i["id"][:8] in {"0110-471", "0449-abd", "0337-90e", "0105-328", "0109-43e", "0100-0b7"}],
        "2–4 kHz 缺口最大（发闷候选）": [i for i in test if i["id"][:8] in {"0423-8bb", "0471-f10"}],
        "4–8 kHz 过量（电音/毛刺候选）": [i for i in test if i["id"][:8] in {"0225-e26", "0205-5e9"}],
        "细节保留最好（对照）": [i for i in test if i["id"][:8] in {"0477-42f", "0404-de8", "0403-d11", "0393-88b"}],
        "典型样本": [i for i in test if i["id"][:8] in {"0545-708", "0426-a35"}],
    }
    seen = {i["id"] for group in groups.values() for i in group}
    missing = [i for i in test if i["id"] not in seen]
    if missing:
        groups["其他"] = missing

    calibration_ids = ["0426-a35", "0449-abd", "0477-42f"]
    calibration = [by_key[("test", next(i["id"] for i in test if i["id"][:8] == short))] for short in calibration_ids]

    def section(title: str, subtitle: str, rows: list[dict], extra: str = "") -> str:
        body = "".join(card(item, extra) for item in rows)
        return f"""
        <section>
          <h2>{title}</h2>
          <p class="section-note">{subtitle}</p>
          {body}
        </section>"""

    calibration_html = section(
        "第 0 步：先做校准（最重要）",
        "每条先听“原音”和“真实频谱重发声”。若真实频谱重发声也有明显电音/糊，问题在声码器或 Mel 表示本身；若它干净、而旧版/新版电音，问题在③预测出来的 Mel。三条分别是典型、抹平最重、细节最好。",
        calibration,
        "calibration",
    )
    test_html = "".join(section(name, "", rows) for name, rows in groups.items() if rows)
    valid_html = section("验证集（12 条，选档时见过）", "与测试集对照；这些条目参与过每 1,000 步的选档。", valid)
    train_html = section("训练集（8 条）", "训练集内的拟合上限参考；训练误差低不代表未见语音好。", train)

    audio_json = json.dumps(audio, ensure_ascii=True, separators=(",", ":")).replace("</", "<\\/")

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第三步重划 001 · 本地试听（自包含）</title>
<style>
  :root {{ --bg:#f6f7f9; --card:#fff; --ink:#1d2330; --muted:#687083; --line:#dfe3ea;
           --good:#0a7a45; --bad:#b42318; --accent:#2457c5; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); padding-bottom:88px;
          font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans SC",sans-serif; }}
  main {{ max-width:1080px; margin:0 auto; padding:28px 18px 30px; }}
  h1 {{ font-size:26px; line-height:1.25; margin:0 0 6px; }}
  h2 {{ font-size:20px; margin:34px 0 8px; padding-top:8px; border-top:2px solid var(--line); }}
  .lead {{ color:var(--muted); margin:0 0 18px; }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px 20px; margin:16px 0; }}
  .panel h3 {{ margin:0 0 8px; font-size:16px; }}
  .panel ul {{ margin:6px 0 0 18px; padding:0; }}
  .kv {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; margin:12px 0; }}
  .kv div {{ background:#f0f3f8; border-radius:8px; padding:10px 12px; }}
  .kv b {{ display:block; font-size:19px; }}
  .kv span {{ color:var(--muted); font-size:12px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin:14px 0; }}
  .card.calibration {{ border-color:#9db5e8; box-shadow:0 0 0 3px #e8efff; }}
  .card header {{ display:flex; justify-content:space-between; gap:12px; align-items:center; flex-wrap:wrap; }}
  .pill {{ display:inline-block; background:#e8efff; color:var(--accent); border-radius:999px; padding:1px 9px; font-size:12px; font-weight:600; }}
  .clip-id {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-weight:700; margin-left:6px; }}
  .muted {{ color:var(--muted); font-size:12px; margin-left:6px; }}
  .text {{ margin:10px 0; font-size:14px; color:#333b4a; }}
  .metrics {{ display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 12px; }}
  .badge {{ display:inline-flex; gap:5px; align-items:baseline; background:#f1f4f9; border:1px solid var(--line);
            border-radius:6px; padding:2px 7px; font-size:12px; font-variant-numeric:tabular-nums; }}
  .badge-label {{ color:var(--muted); }}
  .badge.good {{ background:#e9f7ef; border-color:#b7e2c9; color:var(--good); }}
  .badge.bad {{ background:#fdecea; border-color:#f4c7c2; color:var(--bad); }}
  .tracks {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:8px; }}
  .track-btn {{ border:1px solid var(--line); background:#fafbfc; border-radius:8px; padding:9px 10px;
               font-size:13px; cursor:pointer; text-align:left; color:var(--ink); }}
  .track-btn:hover {{ border-color:var(--accent); background:#f2f6ff; }}
  .track-btn.active {{ border-color:var(--accent); background:#e8efff; color:var(--accent); font-weight:600; }}
  .seq {{ border:1px solid var(--accent); background:#fff; color:var(--accent); border-radius:8px;
          padding:6px 10px; font-size:13px; cursor:pointer; }}
  .seq:hover {{ background:#eef3ff; }}
  .hint {{ color:var(--muted); font-size:12px; margin:10px 0 0; }}
  .section-note {{ color:var(--muted); margin:0 0 10px; }}
  .warn {{ border-left:4px solid #d97706; background:#fffbeb; padding:12px 14px; border-radius:8px; margin:12px 0; }}
  .ok {{ border-left:4px solid var(--good); background:#f0fdf4; padding:12px 14px; border-radius:8px; margin:12px 0; }}
  table {{ border-collapse:collapse; width:100%; font-size:13px; margin:10px 0; }}
  th,td {{ border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
  code {{ background:#eef1f6; padding:1px 5px; border-radius:4px; font-size:13px; }}
  footer {{ color:var(--muted); font-size:12px; margin-top:36px; border-top:1px solid var(--line); padding-top:14px; }}
  #bar {{ position:fixed; left:0; right:0; bottom:0; background:rgba(255,255,255,.97);
          border-top:1px solid var(--line); box-shadow:0 -4px 18px rgba(0,0,0,.06); padding:10px 18px; z-index:10; }}
  #bar .inner {{ max-width:1080px; margin:0 auto; display:flex; gap:12px; align-items:center; }}
  #bar audio {{ flex:1; height:38px; }}
  #now {{ min-width:220px; max-width:42vw; color:var(--muted); font-size:12px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  #stop {{ border:1px solid var(--line); background:#fff; border-radius:8px; padding:7px 12px; cursor:pointer; }}
</style>
</head>
<body>
<main>
  <h1>第三步重划 001 · 本地试听（单文件版）</h1>
  <p class="lead">双击即可打开，不需要服务器、不需要 SSH 转发；音频已嵌入本文件，页面只有一个播放器。四轨已做线性音量对齐（语音 RMS 约 −20 dBFS，峰值 ≤ −1 dBFS），只比较音色与细节，不比较响度。为控制体积，内嵌音频为 80 kbps 单声道 MP3；若怀疑 MP3 自身的高频/毛刺影响判断，可回服务器听同一条的原始 WAV。</p>

  <div class="panel">
    <h3>先看这三行，再决定要不要继续听</h3>
    <ul>
      <li><b>真实频谱重发声（第 2 轨）</b>：把原音的真实 Mel 直接送进同一个 Vocos 声码器。它衡量“声码器 + Mel 表示”本身的上限。</li>
      <li><b>旧版 / 新版（第 3、4 轨）</b>：分别从同一个冻结 HuBERT 特征预测 Mel 再发声。两版只差选档和训练集划分，模型结构、损失、声码器完全相同。</li>
      <li><b>如果第 2 轨也电音/糊</b>：问题在声码器或 100 维 Mel 表示；<b>如果第 2 轨干净、第 3/4 轨电音</b>：问题在③预测的 Mel，不在声码器。</li>
    </ul>
  </div>

  <div class="panel">
    <h3>全量 569 条测试集的客观读数（本页音频只是其中 16 条）</h3>
    <div class="kv">
      <div><b>{pct(0.962, 1)}</b><span>真实频谱重发声 / 原音的短时变化（声码器几乎不抹平）</span></div>
      <div><b>{pct(0.818, 1)}</b><span>新版预测 / 真实频谱的短时变化（抹平约 18%）</span></div>
      <div><b>{pct(0.818, 1)}</b><span>旧版预测 / 真实频谱的短时变化（与新版差 &lt;0.3%）</span></div>
      <div><b>−0.69 dB</b><span>新版 2–4 kHz 占比相对真实频谱（86% 的段偏低）</span></div>
      <div><b>+0.07 dB</b><span>新版 4–8 kHz 占比相对真实频谱（中位几乎持平，但两端都有极端）</span></div>
      <div><b>0.4897 / 0.4919</b><span>新版 / 旧版测试集帧加权 Mel L1（差 0.46%）</span></div>
    </div>
    <p class="hint">短时变化按相邻约 21 ms 的频谱形状变化计算，100% = 与真实频谱重发声相同。测试集 569 段 / 21 场，完全未参与训练和选档；旧版权重训练时见过这 569 段，旧版分数只能作样本内参考。</p>
  </div>

  <div class="warn">
    <b>为什么“两种还是很电音、区别不大”是符合数据的：</b>这次重划只改了“用哪 256 段选 best.pt”和训练/验证/测试的场次划分，没有改模型结构、L1 损失、100 维 Mel 目标或 Vocos。两版权重的测试集 Mel L1 只差 0.46%，短时变化比只差 0.1–0.3 个百分点；569 段里 100% 的段新旧短时变化差 &lt;0.02（2–4 kHz 为 99.6%）。它本来就不是用来修音质的实验。
  </div>

  <div class="ok">
    <b>目前数据支持的归因：</b>问题主要出现在“预测 Mel”这一步，而不是声码器。真实 Mel 过同一个 Vocos 后，短时变化保留 96.2%，三个频带占比与原始差异都 &lt;0.1 dB；预测 Mel 的短时变化只剩 81.8%，2–4 kHz 只剩 74.2%，并且 2–4 kHz 占比中位低 0.69 dB。也就是说：<b>频谱被抹平、2–4 kHz 偏少 → 听起来闷/糊；部分段高频被过度生成（最高 +13.5 dB）→ 听起来毛刺/电音。</b>这两类失败同时存在，所以“又糊又电”并不矛盾。
  </div>

  {calibration_html}

  <h2>测试集 569 条中的 16 条（按失败模式分组）</h2>
  <p class="section-note">先听每组前两条。分组依据是全量测试集的客观统计，不是听感标签；听感仍需你自己判断。</p>
  {test_html}

  {valid_html}
  {train_html}

  <section>
    <h2>怎么用这页做判断</h2>
    <div class="panel">
      <ol>
        <li><b>先校准</b>：第 0 步三条，只对比“原音”和“真实频谱重发声”。如果真实频谱也明显电音，先查声码器/Mel，不要继续调③。</li>
        <li><b>再定位失败模式</b>：抹平组听“啊/哎”拖尾、句尾、连续说话段是否发平；2–4 kHz 缺口组听齿音、爆破音后是否发闷；4–8 kHz 过量组听是否出现金属感、嘶嘶声或毛刺。</li>
        <li><b>最后比新旧</b>：同一句里新旧两轨交替听。若听不出稳定差别，和 0.46% Mel L1、&lt;0.3% 短时变化差一致，不要据此选版本。</li>
        <li><b>不要用 Mel L1 选“好听”</b>：569 段上新版 Mel L1 与短时变化比的相关系数只有 Pearson 0.10 / Spearman −0.25；L1 最低的段并不等于细节最好。选档指标需要换成细节/感知指标。</li>
      </ol>
    </div>
  </section>

  <section>
    <h2>数据支持的下一步（按性价比排序）</h2>
    <div class="panel">
      <table>
        <tr><th>优先级</th><th>动作</th><th>为什么现在值得做</th><th>代价/门槛</th></tr>
        <tr><td>1</td><td>第 6 层 + 第 12 层 HuBERT 融合，同解码器同预算重训</td><td>第 6 层单独用时 Mel 误差 0.4828（末层 0.5232）、声纹 0.7162（0.7027），但转写 6/148（4/148）、停顿 +8.84 dB；融合可能同时拿到细节和内容</td><td>1 次 27,540 步，约 20 分钟；门槛：短时变化 ≥0.88、2–4 kHz ≥−0.4 dB，且字词/声纹/停顿不退</td></tr>
        <tr><td>2</td><td>加宽解码器（128→256/512）+ 多尺度 STFT 或 Mel 细节损失</td><td>加宽到 256 已把 2–4 kHz 缺口从 −2.23 改善到 −1.86 dB（九段），但仍不够；L1 本身与细节不相关，需要直接惩罚抹平</td><td>1–2 次 20–30 分钟；先做单变量对照</td></tr>
        <tr><td>3</td><td>对抗/感知目标（Mel 判别器或波形判别器），或 flow/diffusion 生成 Mel</td><td>这是最直接针对“电音/过度平滑”的目标；真实 Mel 过声码器干净，说明上限在预测 Mel，不在声码器</td><td>1–3 小时，训练稳定性风险高；先小预算验证</td></tr>
        <tr><td>4</td><td>加入 F0/能量/清浊作为条件</td><td>封存测评里新版音高误差 30 音分（真实频谱 10）、清浊误报 4.4%（1.1%）；这些会贡献机器人感</td><td>需要额外特征提取与重训；中等代价</td></tr>
        <tr><td>5</td><td>微调 Vocos 或换声码器</td><td>真实 Mel 重发声已保留 96.2% 短时变化、频带差 &lt;0.1 dB，声码器不是主因；微调只能掩盖预测 Mel 的分布偏移</td><td>不推荐作为首选，容易把误差学成“好听”</td></tr>
      </table>
      <p class="hint">以上是据现有实验的排序，不是已完成的训练结论。新一轮训练需要单独确认卡与时窗；本轮没有启动新训练。</p>
    </div>
  </section>

  <footer>
    证据：<code>研究记录/实验/第三步重划-001/</code> 的 <code>结果.md</code>、<code>spectral-test.json</code>、<code>spectral-test-summary.json</code>、<code>pauses-test.json</code>；九段频段诊断见 <code>研究记录/实验/层与还原对照-001/频段诊断.md</code>；短时变化四路见 <code>研究记录/实验/短时变化四路-001/结果.md</code>。本页只嵌入 36 条诊断音频（8 训练 + 12 验证 + 16 测试），完整 569 条三/四轨音频仍在服务器 <code>render/full/</code>，未打包进仓库。音频已做等 RMS 播放处理；听评结论仍需你本人签字。
  </footer>
</main>

<div id="bar">
  <div class="inner">
    <audio id="player" controls preload="none"></audio>
    <div id="now">未播放</div>
    <button id="stop" onclick="stopPlayer()">停止</button>
  </div>
</div>

<script>
const AUDIO = {audio_json};
const player = document.getElementById('player');
const now = document.getElementById('now');
let active = null;

function setNow(text) {{ now.textContent = text; }}

function playKey(button) {{
  const key = button.dataset.key;
  const src = AUDIO[key];
  if (!src) {{ alert('缺少音频：' + key); return; }}
  player.src = 'data:audio/mpeg;base64,' + src;
  player.play().catch(() => {{}});
  if (active) active.classList.remove('active');
  active = button;
  active.classList.add('active');
  setNow(button.dataset.clip + ' · ' + button.textContent);
}}

function stopPlayer() {{
  player.pause();
  player.removeAttribute('src');
  player.load();
  if (active) active.classList.remove('active');
  active = null;
  setNow('未播放');
}}

function waitEnded(timeoutMs) {{
  return new Promise(resolve => {{
    let done = false;
    const finish = () => {{
      if (done) return;
      done = true;
      player.removeEventListener('ended', finish);
      resolve();
    }};
    player.addEventListener('ended', finish);
    setTimeout(finish, timeoutMs);
  }});
}}

async function playSequential(button) {{
  const card = button.closest('.card');
  const buttons = [...card.querySelectorAll('.track-btn')];
  button.disabled = true;
  const oldText = button.textContent;
  try {{
    for (let i = 0; i < buttons.length; i++) {{
      button.textContent = `播放第 ${{i + 1}} / ${{buttons.length}} 轨…`;
      playKey(buttons[i]);
      await new Promise(resolve => {{
        if (player.readyState >= 1) return resolve();
        player.addEventListener('loadedmetadata', resolve, {{ once: true }});
        setTimeout(resolve, 3000);
      }});
      const seconds = isFinite(player.duration) && player.duration > 0 ? player.duration : 12;
      await waitEnded(Math.max(2000, seconds * 1000 + 1500));
      await new Promise(r => setTimeout(r, 250));
    }}
  }} finally {{
    button.disabled = false;
    button.textContent = oldText;
  }}
}}
</script>
</body>
</html>
"""
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
