#!/usr/bin/env python3
"""Combine a base evaluation directory and selected candidate tracks into one page.

Base directory must contain `tracks.json` with A_original / B_real_features /
D_baseline.  Each `--entry key|label|dir|source` adds one candidate track from
`dir/tracks.json` (source defaults to `candidate`).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf

TARGET_RMS_DBFS = -20.0
TARGET_PEAK_DBFS = -1.0

BASE_KEYS = [("A_original", "A 原音"), ("B_real_features", "B 真实特征→③"), ("D_baseline", "D 基线新②→③")]


def median(values):
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(statistics.median(clean)) if clean else None


def read_cases(path: Path) -> dict:
    data = json.loads((path / "tracks.json").read_text(encoding="utf-8"))
    return {case["case_id"]: case for case in data["cases"]}


def audio_data(path: Path) -> str:
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def write_normalized(source: Path, target: Path) -> None:
    data, rate = sf.read(str(source), dtype="float32", always_2d=True)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    peak = float(np.max(np.abs(mono)))
    if rms >= 1e-8 and peak >= 1e-8:
        gain = 10.0 ** (TARGET_RMS_DBFS / 20.0) / rms
        ceiling = 10.0 ** (TARGET_PEAK_DBFS / 20.0) / peak
        mono = np.ascontiguousarray(mono * min(gain, ceiling), dtype=np.float32)
    sf.write(str(target), mono, rate, subtype="PCM_16")


def parse_entry(text: str):
    parts = text.split("|")
    if len(parts) not in (3, 4):
        raise SystemExit(f"bad --entry (want key|label|dir[|source]): {text}")
    key, label, directory = parts[:3]
    source = parts[3] if len(parts) == 4 else "candidate"
    return key, label, Path(directory), source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--entry", action="append", default=[], help="key|label|dir[|source]")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    audio_dir = args.out / "audio"
    audio_dir.mkdir(mode=0o700)
    entries = [parse_entry(item) for item in args.entry]
    base_cases = read_cases(args.base)
    entry_cases = {key: read_cases(directory) for key, _, directory, _ in entries}
    track_order = [key for key, _ in BASE_KEYS] + [key for key, _, _, _ in entries]
    labels = dict(BASE_KEYS) | {key: label for key, label, _, _ in entries}

    cases = []
    for case_id in sorted(base_cases):
        tracks = {}
        sources = [(key, args.base, base_cases[case_id]["tracks"][key]) for key, _ in BASE_KEYS]
        sources += [(key, directory, entry_cases[key][case_id]["tracks"][source])
                    for key, _, directory, source in entries]
        for key, directory, track in sources:
            source_path = directory / track["audio"]
            target = audio_dir / f"{case_id}-{key}.wav"
            write_normalized(source_path, target)
            tracks[key] = {
                "label": labels[key],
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
            "source": base_cases[case_id]["source"],
            "text": base_cases[case_id]["text"],
            "tracks": tracks,
        })

    summary = {"cases": len(cases), "tracks": {}}
    for key in track_order:
        selected = [case["tracks"][key] for case in cases]
        summary["tracks"][key] = {
            "label": labels[key],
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
        for key in track_order:
            track = case["tracks"][key]
            tracks[key] = {
                "label": labels[key],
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
    payload = json.dumps({"cases": data_cases, "track_order": track_order},
                         ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>满秩 direct + 细节损失 · 候选听感页</title>
<style>
body{font-family:system-ui,-apple-system,"Noto Sans SC",sans-serif;max-width:1400px;margin:24px auto;padding:0 16px;line-height:1.55;color:#1f2328;background:#f6f7f9}
h1{font-size:22px;margin:0 0 6px}.sub{color:#57606a;font-size:13px;margin:0 0 16px}
.case{background:#fff;border:1px solid #d8dee4;border-radius:10px;padding:14px 16px;margin:0 0 16px}
.case h2{font-size:17px;margin:0 0 6px}.meta{color:#6e7781;font-size:13px;font-weight:400;margin-left:8px}
.text{background:#f6f8fa;border-radius:7px;padding:9px 11px;font-size:14px;margin:0 0 10px}
.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13.5px;min-width:1120px}
th,td{border:1px solid #e1e6eb;padding:7px 8px;text-align:left;vertical-align:middle}th{background:#f6f8fa;white-space:nowrap}
audio{height:34px;width:280px;max-width:100%}.num{font-variant-numeric:tabular-nums;white-space:nowrap}.warn{color:#b42318;font-weight:600}
.note{color:#57606a;font-size:12.5px;margin-top:8px}
</style></head><body>
<h1>满秩 direct + 细节损失 · 候选听感页</h1>
<p class="sub">A=原音；B=真实特征→③；D=新②基线；其余为满秩 direct + 细节损失候选。所有音频统一到 -20 dBFS RMS / -1 dBFS 峰值，内嵌可断网播放。指标分开报告，不合成总分。</p>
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
