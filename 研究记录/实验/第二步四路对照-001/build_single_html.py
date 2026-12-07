#!/usr/bin/env python3
"""Build one self-contained HTML page with all four-track audio embedded."""

from __future__ import annotations

import base64
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACKS = ["A_original", "B_real_features", "C_old_text", "D_new_text"]
LABELS = {
    "A_original": "A 原音",
    "B_real_features": "B 真实特征→③",
    "C_old_text": "C 旧②→③",
    "D_new_text": "D 新②→③",
}
SEED = 20261206


def main() -> int:
    tracks = json.loads((HERE / "tracks.json").read_text(encoding="utf-8"))
    cases = tracks["cases"]
    if len(cases) != 9:
        raise SystemExit(f"expected 9 cases, got {len(cases)}")
    blind_order = {}
    rng = random.Random(SEED)
    data_cases = []
    for case in cases:
        order = TRACKS[:]
        rng.shuffle(order)
        blind_order[case["case_id"]] = order
        embedded = {}
        for key in TRACKS:
            track = case["tracks"][key]
            audio_path = HERE / track["audio"]
            raw = audio_path.read_bytes()
            embedded[key] = {
                "label": LABELS[key],
                "audio": "data:audio/wav;base64," + base64.b64encode(raw).decode("ascii"),
                "duration_s": track["duration_s"],
                "duration_dev_s": track["duration_dev_s"],
                "duration_dev_ratio": track["duration_dev_ratio"],
                "speaker_cosine": track["speaker_cosine"],
                "pause_count": track["pause_count"],
                "longest_pause_s": track["longest_pause_s"],
                "pause_ratio": track["pause_ratio"],
                "pause_count_200ms": track.get("pause_count_200ms"),
                "longest_pause_200ms_s": track.get("longest_pause_200ms_s"),
                "pause_ratio_200ms": track.get("pause_ratio_200ms"),
                "hit_limit": track.get("hit_limit", False),
                "unknown_tokens": track.get("unknown_tokens", 0),
                "generated_frames": track.get("generated_frames"),
                "feature_frames": track.get("feature_frames"),
                "text_tokens": track.get("text_tokens"),
                "punctuation_removed": track.get("punctuation_removed"),
            }
        data_cases.append({
            "case_id": case["case_id"],
            "source": case["source"],
            "text": case["text"],
            "duration_original_s": case["duration_original_s"],
            "tracks": embedded,
        })
    blind_b64 = base64.b64encode(
        json.dumps(blind_order, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    data = {
        "seed": SEED,
        "track_order": TRACKS,
        "labels": LABELS,
        "cases": data_cases,
        "blind_order_b64": blind_b64,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", payload)
    output = HERE / "听感对比.html"
    output.write_text(html, encoding="utf-8")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest = {
        "file": output.name,
        "bytes": output.stat().st_size,
        "sha256": digest,
        "cases": len(data_cases),
        "tracks": len(data_cases) * len(TRACKS),
        "seed": SEED,
        "generated_at": data["generated_at"],
    }
    (HERE / "听感对比.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第二步四路对照 · 本地听感页</title>
<style>
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; font-family: system-ui, -apple-system, "Noto Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif; line-height: 1.55; color: #1f2328; background: #f6f7f9; }
header { position: sticky; top: 0; z-index: 10; background: rgba(255,255,255,.96); border-bottom: 1px solid #d8dee4; padding: 14px 18px 12px; backdrop-filter: blur(8px); }
h1 { margin: 0 0 4px; font-size: 21px; }
.sub { margin: 0 0 10px; color: #57606a; font-size: 13px; }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
button { border: 1px solid #c8d1da; background: #fff; color: #24292f; border-radius: 7px; padding: 6px 12px; font-size: 14px; cursor: pointer; }
button:hover { background: #f3f4f6; }
button.active { background: #1f6feb; border-color: #1f6feb; color: #fff; }
button[hidden] { display: none; }
.note { margin: 8px 0 0; color: #57606a; font-size: 12.5px; }
main { max-width: 1220px; margin: 0 auto; padding: 18px; }
.case { background: #fff; border: 1px solid #d8dee4; border-radius: 10px; padding: 14px 16px; margin: 0 0 16px; box-shadow: 0 1px 2px rgba(27,31,36,.04); }
.case h2 { margin: 0 0 6px; font-size: 17px; }
.case h2 .meta { color: #6e7781; font-weight: 400; font-size: 13px; margin-left: 8px; }
.text { margin: 0 0 10px; background: #f6f8fa; border-radius: 7px; padding: 9px 11px; font-size: 14px; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; min-width: 880px; }
th, td { border: 1px solid #e1e6eb; padding: 7px 8px; text-align: left; vertical-align: middle; }
th { background: #f6f8fa; font-weight: 600; white-space: nowrap; }
td.num { white-space: nowrap; font-variant-numeric: tabular-nums; }
td.warn { color: #b42318; font-weight: 600; }
td.dim { color: #8c959f; }
audio { height: 34px; width: 300px; max-width: 100%; }
input[type=number] { width: 66px; padding: 4px 6px; }
input[type=text] { width: 100%; min-width: 120px; padding: 4px 6px; }
.answer { margin: 8px 0 0; font-size: 13px; color: #0a3069; background: #ddf4ff; border-radius: 6px; padding: 7px 9px; }
.legend { font-size: 12.5px; color: #57606a; margin-top: 8px; }
.badge { display: inline-block; font-size: 11.5px; padding: 1px 6px; border-radius: 999px; background: #eef1f4; color: #57606a; margin-left: 6px; }
.badge.red { background: #ffebe9; color: #b42318; }
footer { max-width: 1220px; margin: 0 auto; padding: 0 18px 28px; color: #6e7781; font-size: 12.5px; }
@media (max-width: 720px) { main { padding: 12px; } .case { padding: 12px; } audio { width: 240px; } }
</style>
</head>
<body>
<header>
  <h1>第二步四路对照 · 本地听感页</h1>
  <p class="sub">固定九段真实开发题；A=原音，B=真实特征→③，C=旧②→③，D=新②→③。所有音频已内嵌，断网可播放。</p>
  <div class="controls">
    <button id="mode-labeled" class="active" type="button">标注模式</button>
    <button id="mode-blind" type="button">盲听模式</button>
    <button id="reveal" type="button" hidden>显示答案</button>
    <button id="download" type="button" hidden>下载评分 CSV</button>
  </div>
  <p class="note" id="mode-note">标注模式：四轨身份和指标都可见。盲听模式：每段 P01–P04 随机排序，隐藏身份和指标；先听再评分，最后点“显示答案”。</p>
</header>
<main id="app"></main>
<footer>
  <p>指标口径：声纹为 CAM++ 固定 26 模板的最大余弦；停顿为去首尾静音后的内部停顿（≥100 ms）；时长偏差相对 A。指标分开报告，不合成总分。</p>
  <p>页面内嵌 36 条 24 kHz WAV；答案经过 base64 编码后放在同一文件里，默认不显示。要严格盲听，先不要查看源码。</p>
</footer>
<script>
const DATA = __DATA__;
const BLIND_ORDER = JSON.parse(atob(DATA.blind_order_b64));
const TRACK_ORDER = DATA.track_order;
const LABELS = DATA.labels;
const scores = {};
let mode = "labeled";
let revealed = false;

const app = document.getElementById("app");
const btnLabeled = document.getElementById("mode-labeled");
const btnBlind = document.getElementById("mode-blind");
const btnReveal = document.getElementById("reveal");
const btnDownload = document.getElementById("download");
const modeNote = document.getElementById("mode-note");

function esc(value) {
  return String(value == null ? "" : value).replace(/[&<>"']/g, function (ch) {
    return {"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[ch];
  });
}
function pct(value) { return (Number(value) * 100).toFixed(1) + "%"; }
function signedPct(value) { const v = Number(value); return (v >= 0 ? "+" : "") + (v * 100).toFixed(1) + "%"; }
function signed(value, digits) { const v = Number(value); return (v >= 0 ? "+" : "") + v.toFixed(digits); }
function fixed(value, digits) { return Number(value).toFixed(digits); }
function audioTag(src) { return '<audio controls preload="none" src="' + src + '"></audio>'; }
function labelOf(key) { return LABELS[key] || key; }
function blindLabel(index) { return "P" + String(index + 1).padStart(2, "0"); }

function trackNotes(track) {
  const parts = [];
  if (track.hit_limit) parts.push('<span class="badge red">触顶</span>');
  if (Number(track.unknown_tokens) > 0) parts.push('<span class="badge red">未知 ' + Number(track.unknown_tokens) + '</span>');
  if (track.generated_frames) parts.push('<span class="badge">' + track.generated_frames + ' 帧</span>');
  if (track.feature_frames) parts.push('<span class="badge">' + track.feature_frames + ' 帧</span>');
  return parts.join(" ");
}

function renderLabeled() {
  app.innerHTML = DATA.cases.map(function (c) {
    const rows = TRACK_ORDER.map(function (key) {
      const t = c.tracks[key];
      const warn = Math.abs(Number(t.duration_dev_ratio)) >= 0.10;
      const dim = Number(t.pause_count) === 0 && key !== "A_original" ? " dim" : "";
      return '<tr>' +
        '<td><b>' + esc(t.label) + '</b></td>' +
        '<td>' + audioTag(t.audio) + '</td>' +
        '<td class="num">' + fixed(t.speaker_cosine, 3) + '</td>' +
        '<td class="num">' + fixed(t.duration_s, 3) + ' s</td>' +
        '<td class="num' + (warn ? ' warn' : '') + '">' + signed(t.duration_dev_s, 3) + ' s (' + signedPct(t.duration_dev_ratio) + ')</td>' +
        '<td class="num' + dim + '">' + t.pause_count + '</td>' +
        '<td class="num">' + fixed(t.longest_pause_s, 2) + ' s</td>' +
        '<td class="num">' + pct(t.pause_ratio) + '</td>' +
        '<td>' + trackNotes(t) + '</td>' +
        '</tr>';
    }).join("");
    return '<section class="case">' +
      '<h2>' + esc(c.case_id) + ' <span class="meta">' + esc(c.source) + ' · A=' + fixed(c.duration_original_s, 3) + ' s</span></h2>' +
      '<p class="text">参考文字：' + esc(c.text) + '</p>' +
      '<div class="table-wrap"><table><thead><tr>' +
      '<th>轨</th><th>试听</th><th>声纹余弦</th><th>时长</th><th>时长偏差</th><th>停顿次数</th><th>最长停顿</th><th>停顿占比</th><th>备注</th>' +
      '</tr></thead><tbody>' + rows + '</tbody></table></div>' +
      '<p class="legend">C/D 输入已剥标点；未知 token 表示该②词表未覆盖。红色时长偏差 ≥10%。</p>' +
      '</section>';
  }).join("");
}

function renderBlind() {
  app.innerHTML = DATA.cases.map(function (c) {
    const order = BLIND_ORDER[c.case_id];
    const rows = order.map(function (key, index) {
      const label = blindLabel(index);
      const t = c.tracks[key];
      const scoreKey = c.case_id + "|" + label;
      const saved = scores[scoreKey] || {};
      return '<tr>' +
        '<td><b>' + label + '</b></td>' +
        '<td>' + audioTag(t.audio) + '</td>' +
        '<td><input type="number" min="1" max="5" step="1" value="' + esc(saved.score || "") + '" data-key="' + esc(scoreKey) + '" data-field="score" aria-label="评分"></td>' +
        '<td><input type="text" value="' + esc(saved.note || "") + '" data-key="' + esc(scoreKey) + '" data-field="note" placeholder="备注" aria-label="备注"></td>' +
        '</tr>';
    }).join("");
    const answer = revealed ? '<p class="answer">答案：' + order.map(function (key, index) {
      return blindLabel(index) + "=" + esc(labelOf(key));
    }).join("，") + '</p>' : "";
    return '<section class="case">' +
      '<h2>' + esc(c.case_id) + ' <span class="meta">' + esc(c.source) + '</span></h2>' +
      '<p class="text">参考文字：' + esc(c.text) + '</p>' +
      '<div class="table-wrap"><table><thead><tr><th>编号</th><th>试听</th><th>评分 1–5</th><th>备注</th></tr></thead><tbody>' + rows + '</tbody></table></div>' +
      answer +
      '</section>';
  }).join("");
}

function render() {
  btnLabeled.classList.toggle("active", mode === "labeled");
  btnBlind.classList.toggle("active", mode === "blind");
  btnReveal.hidden = mode !== "blind";
  btnDownload.hidden = mode !== "blind";
  btnReveal.textContent = revealed ? "隐藏答案" : "显示答案";
  modeNote.textContent = mode === "labeled"
    ? "标注模式：四轨身份和指标都可见。盲听模式：每段 P01–P04 随机排序，隐藏身份和指标；先听再评分，最后点“显示答案”。"
    : "盲听模式：P01–P04 的顺序每段独立随机，身份和指标已隐藏。先听、评分、写备注；需要核对时再点“显示答案”。";
  if (mode === "labeled") renderLabeled(); else renderBlind();
}

btnLabeled.addEventListener("click", function () { mode = "labeled"; render(); });
btnBlind.addEventListener("click", function () { mode = "blind"; render(); });
btnReveal.addEventListener("click", function () { revealed = !revealed; render(); });

app.addEventListener("input", function (event) {
  const target = event.target;
  const key = target && target.dataset ? target.dataset.key : null;
  if (!key) return;
  scores[key] = scores[key] || {};
  scores[key][target.dataset.field] = target.value;
});

function csvCell(value) {
  const text = String(value == null ? "" : value).replace(/"/g, '""');
  return '"' + text + '"';
}

btnDownload.addEventListener("click", function () {
  const lines = ["case_id,P01,P02,P03,P04,备注P01,备注P02,备注P03,备注P04"];
  DATA.cases.forEach(function (c) {
    const order = BLIND_ORDER[c.case_id];
    const scoreRow = [];
    const noteRow = [];
    order.forEach(function (_, index) {
      const key = c.case_id + "|" + blindLabel(index);
      const saved = scores[key] || {};
      scoreRow.push(saved.score || "");
      noteRow.push(csvCell(saved.note || ""));
    });
    lines.push([c.case_id].concat(scoreRow).concat(noteRow).join(","));
  });
  const blob = new Blob(["\ufeff" + lines.join("\n") + "\n"], {type: "text/csv;charset=utf-8"});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "四路盲听评分.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
});

render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
