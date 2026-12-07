#!/usr/bin/env python3
"""Combine the A-detail and B-flow evaluation pages into one 5-track page."""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import statistics
from pathlib import Path

TRACKS = [
    ("A_original", "A 原音"),
    ("B_real_features", "B 真实特征→③"),
    ("D_baseline", "D 基线新②→③"),
    ("A_detail", "A 细节损失续练"),
    ("B_flow", "B 全秩 flow"),
]


def median(values):
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(statistics.median(clean)) if clean else None


def read_cases(path: Path) -> dict:
    data = json.loads((path / "tracks.json").read_text(encoding="utf-8"))
    return {case["case_id"]: case for case in data["cases"]}


def audio_data(path: Path) -> str:
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    audio_dir = args.out / "audio"
    audio_dir.mkdir(mode=0o700)
    a_cases = read_cases(args.a)
    b_cases = read_cases(args.b)
    cases = []
    for case_id in sorted(a_cases):
        a = a_cases[case_id]
        b = b_cases[case_id]
        sources = {
            "A_original": (args.a, a["tracks"]["A_original"]),
            "B_real_features": (args.a, a["tracks"]["B_real_features"]),
            "D_baseline": (args.a, a["tracks"]["D_baseline"]),
            "A_detail": (args.a, a["tracks"]["candidate"]),
            "B_flow": (args.b, b["tracks"]["candidate"]),
        }
        tracks = {}
        for key, label in TRACKS:
            base, track = sources[key]
            source = base / track["audio"]
            target = audio_dir / f"{case_id}-{key}.wav"
            target.write_bytes(source.read_bytes())
            tracks[key] = {
                "label": label,
                "audio": f"audio/{target.name}",
                "duration_s": track["duration_s"],
                "duration_dev_s": track["duration_dev_s"],
                "duration_dev_ratio": track["duration_dev_ratio"],
                "speaker_cosine": track["speaker_cosine"],
                "pause_count": track["pause_count"],
                "longest_pause_s": track["longest_pause_s"],
                "pause_ratio": track["pause_ratio"],
                "notes": track.get("notes", ""),
            }
        cases.append({
            "case_id": case_id,
            "source": a["source"],
            "text": a["text"],
            "tracks": tracks,
        })

    summary = {"cases": len(cases), "tracks": {}}
    for key, label in TRACKS:
        selected = [case["tracks"][key] for case in cases]
        summary["tracks"][key] = {
            "label": label,
            "speaker_cosine_median": median([item["speaker_cosine"] for item in selected]),
            "duration_dev_ratio_median": median([item["duration_dev_ratio"] for item in selected]),
            "pause_count_median": median([item["pause_count"] for item in selected]),
            "longest_pause_s_median": median([item["longest_pause_s"] for item in selected]),
            "pause_ratio_median": median([item["pause_ratio"] for item in selected]),
            "total_duration_s": float(sum(item["duration_s"] for item in selected)),
        }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    data_cases = []
    for case in cases:
        tracks = {}
        for key, label in TRACKS:
            track = case["tracks"][key]
            tracks[key] = {
                "label": label,
                "audio": audio_data(args.out / track["audio"]),
                "duration_s": track["duration_s"],
                "duration_dev_s": track["duration_dev_s"],
                "duration_dev_ratio": track["duration_dev_ratio"],
                "speaker_cosine": track["speaker_cosine"],
                "pause_count": track["pause_count"],
                "longest_pause_s": track["longest_pause_s"],
                "pause_ratio": track["pause_ratio"],
                "notes": track.get("notes", ""),
            }
        data_cases.append({"case_id": case["case_id"], "source": case["source"], "text": case["text"], "tracks": tracks})
    payload = json.dumps({"cases": data_cases, "track_order": [key for key, _ in TRACKS]},
                         ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>第二步细节续练 · 最终听感页</title>
<style>
body{font-family:system-ui,-apple-system,"Noto Sans SC",sans-serif;max-width:1280px;margin:24px auto;padding:0 16px;line-height:1.55;color:#1f2328;background:#f6f7f9}
h1{font-size:22px;margin:0 0 6px}.sub{color:#57606a;font-size:13px;margin:0 0 16px}
.case{background:#fff;border:1px solid #d8dee4;border-radius:10px;padding:14px 16px;margin:0 0 16px}
.case h2{font-size:17px;margin:0 0 6px}.meta{color:#6e7781;font-size:13px;font-weight:400;margin-left:8px}
.text{background:#f6f8fa;border-radius:7px;padding:9px 11px;font-size:14px;margin:0 0 10px}
.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13.5px;min-width:980px}
th,td{border:1px solid #e1e6eb;padding:7px 8px;text-align:left;vertical-align:middle}th{background:#f6f8fa;white-space:nowrap}
audio{height:34px;width:280px;max-width:100%}.num{font-variant-numeric:tabular-nums;white-space:nowrap}.warn{color:#b42318;font-weight:600}
.note{color:#57606a;font-size:12.5px;margin-top:8px}
</style></head><body>
<h1>第二步细节续练 · 最终听感页</h1>
<p class="sub">A=原音；B=真实特征→③；D=当前新②→③基线；A 细节=细节损失续练；B 全秩=全秩 flow。所有音频内嵌，断网可播放。指标分开报告，不合成总分。</p>
<main id="app"></main>
<script>
const DATA=__DATA__;
const app=document.getElementById("app");
function esc(v){return String(v==null?"":v).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));}
function pct(v){return (Number(v)*100).toFixed(1)+"%";}
function spct(v){const x=Number(v);return (x>=0?"+":"")+(x*100).toFixed(1)+"%";}
function sgn(v,d){const x=Number(v);return (x>=0?"+":"")+x.toFixed(d);}
function fix(v,d){return Number(v).toFixed(d);}
app.innerHTML=DATA.cases.map(c=>{
 const rows=DATA.track_order.map(k=>{const t=c.tracks[k];const warn=Math.abs(Number(t.duration_dev_ratio))>=0.10;
  return `<tr><td><b>${esc(t.label)}</b></td><td><audio controls preload="none" src="${t.audio}"></audio></td>
  <td class="num">${fix(t.speaker_cosine,3)}</td><td class="num">${fix(t.duration_s,3)} s</td>
  <td class="num${warn?" warn":""}">${sgn(t.duration_dev_s,3)} s (${spct(t.duration_dev_ratio)})</td>
  <td class="num">${t.pause_count}</td><td class="num">${fix(t.longest_pause_s,2)} s</td><td class="num">${pct(t.pause_ratio)}</td>
  <td>${esc(t.notes||"")}</td></tr>`;}).join("");
 return `<section class="case"><h2>${esc(c.case_id)} <span class="meta">${esc(c.source)}</span></h2>
 <p class="text">参考文字：${esc(c.text)}</p><div class="table-wrap"><table><thead><tr>
 <th>轨</th><th>试听</th><th>声纹余弦</th><th>时长</th><th>时长偏差</th><th>停顿次数</th><th>最长停顿</th><th>停顿占比</th><th>备注</th>
 </tr></thead><tbody>${rows}</tbody></table></div></section>`;}).join("");
</script></body></html>"""
    (args.out / "index.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
