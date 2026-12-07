#!/usr/bin/env python3
"""Add CAM++ speaker scores to the rendered four-track output and build pages."""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
import random
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path("/data/wsl/语音信息合成")
sys.path.insert(0, str(ROOT / "程序/UCAS-Speech-Dataset"))

SPEAKER_MODEL = ROOT / "模型/campplus"
SPEAKER_TEMPLATE = ROOT / "程序/UCAS-Speech-Dataset/说话声纹.json"
TRACKS = {
    "A_original": "A 原音",
    "B_real_features": "B 真实特征→③",
    "D_baseline": "D 基线新②→③",
    "candidate": "候选",
}
TRACK_ORDER = list(TRACKS)
TARGET_RMS_DBFS = -20.0
TARGET_PEAK_DBFS = -1.0


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_mono(path: Path, target_rate: int) -> np.ndarray:
    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError(f"empty audio: {path}")
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    if rate != target_rate:
        try:
            import librosa

            mono = librosa.resample(mono, orig_sr=rate, target_sr=target_rate)
        except Exception:
            import torch
            import torchaudio.functional as torch_audio

            mono = torch_audio.resample(
                torch.from_numpy(np.ascontiguousarray(mono)), rate, target_rate
            ).numpy()
    return np.ascontiguousarray(mono, dtype=np.float32)


def loudness_match(data: np.ndarray) -> np.ndarray:
    if data.size == 0:
        return data.astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
    peak = float(np.max(np.abs(data)))
    if rms < 1e-8 or peak < 1e-8:
        return np.zeros_like(data)
    gain = 10.0 ** (TARGET_RMS_DBFS / 20.0) / rms
    ceiling = 10.0 ** (TARGET_PEAK_DBFS / 20.0) / peak
    return np.ascontiguousarray(data * min(gain, ceiling), dtype=np.float32)


class Speaker:
    def __init__(self):
        from voicedata.adapters.campplus import CampplusAdapter
        from voicedata.sv import load_templates

        class _Config:
            def model_dir(self, name: str) -> Path:
                if name != "sv":
                    raise KeyError(name)
                return SPEAKER_MODEL

            def device(self) -> str:
                return "cpu"

            def get(self, key: str, default=None):
                return default

        self.adapter = CampplusAdapter(_Config())
        self.adapter.load()
        self.templates = load_templates(SPEAKER_TEMPLATE)

    def cosine(self, path: Path, temporary: Path) -> float:
        wave = loudness_match(read_mono(path, 16000))
        target = temporary / f"{path.stem}.wav"
        sf.write(str(target), wave, 16000, subtype="PCM_16")
        embedding = self.adapter.embed([str(target)])[0]
        if not np.isfinite(embedding).all():
            raise ValueError(f"invalid speaker embedding: {path}")
        return float(np.clip(self.templates @ embedding, -1.0, 1.0).max())


def median(values):
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.median(clean)) if clean else None


def mean(values):
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(clean)) if clean else None


def summarize(cases: list[dict]) -> dict:
    summary = {"n_cases": len(cases), "tracks": {}, "complete": len(cases) == 9}
    for key in TRACK_ORDER:
        rows = [case["tracks"][key] for case in cases]
        summary["tracks"][key] = {
            "label": rows[0].get("label", TRACKS[key]),
            "n": len(rows),
            "speaker_cosine_median": median([row["speaker_cosine"] for row in rows]),
            "speaker_cosine_mean": mean([row["speaker_cosine"] for row in rows]),
            "duration_dev_s_median": median([row["duration_dev_s"] for row in rows]),
            "duration_dev_ratio_median": median([row["duration_dev_ratio"] for row in rows]),
            "pause_count_median": median([row["pause_count"] for row in rows]),
            "pause_count_mean": mean([row["pause_count"] for row in rows]),
            "longest_pause_s_median": median([row["longest_pause_s"] for row in rows]),
            "pause_ratio_median": median([row["pause_ratio"] for row in rows]),
            "pause_count_200ms_median": median([row.get("pause_count_200ms") for row in rows]),
            "longest_pause_200ms_s_median": median([row.get("longest_pause_200ms_s") for row in rows]),
            "pause_ratio_200ms_median": median([row.get("pause_ratio_200ms") for row in rows]),
            "total_duration_s": float(sum(row["duration_s"] for row in rows)),
            "hit_limit_count": int(sum(bool(row.get("hit_limit")) for row in rows)),
            "unknown_token_total": int(sum(row.get("unknown_tokens", 0) for row in rows)),
        }
    summary["notes"] = [
        "A=original 24 kHz copy; B=real HuBERT layer-12 features through the same reducer/vocoder; "
        "C=old 507-row direct text model; D=new 1448-row coverage-expanded direct text model.",
        "Pause metrics exclude leading/trailing silence and count internal gaps >=100 ms; "
        "the 200 ms columns are a sensitivity check.",
        "Speaker cosine is the maximum cosine against the fixed 26-template CAM++ set.",
        "No single aggregate score is computed; the four tracks are reported separately.",
        "C/D text input is punctuation-stripped to match the training frontend; punctuation_removed is recorded.",
    ]
    return summary


def build_page(out: Path, cases: list[dict]) -> Path:
    data_cases = []
    for case in cases:
        tracks = {}
        for key in TRACK_ORDER:
            track = case["tracks"][key]
            raw = (out / track["audio"]).read_bytes()
            tracks[key] = {
                "label": track.get("label", TRACKS[key]),
                "audio": "data:audio/wav;base64," + base64.b64encode(raw).decode("ascii"),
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
    payload = json.dumps({"cases": data_cases, "track_order": TRACK_ORDER}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>第二步细节续练 · 候选听感页</title>
<style>
body{font-family:system-ui,-apple-system,"Noto Sans SC",sans-serif;max-width:1220px;margin:24px auto;padding:0 16px;line-height:1.55;color:#1f2328;background:#f6f7f9}
h1{font-size:22px;margin:0 0 6px}.sub{color:#57606a;font-size:13px;margin:0 0 16px}
.case{background:#fff;border:1px solid #d8dee4;border-radius:10px;padding:14px 16px;margin:0 0 16px}
.case h2{font-size:17px;margin:0 0 6px}.meta{color:#6e7781;font-size:13px;font-weight:400;margin-left:8px}
.text{background:#f6f8fa;border-radius:7px;padding:9px 11px;font-size:14px;margin:0 0 10px}
.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13.5px;min-width:900px}
th,td{border:1px solid #e1e6eb;padding:7px 8px;text-align:left;vertical-align:middle}th{background:#f6f8fa;white-space:nowrap}
audio{height:34px;width:300px;max-width:100%}.num{font-variant-numeric:tabular-nums;white-space:nowrap}.warn{color:#b42318;font-weight:600}
.note{color:#57606a;font-size:12.5px;margin-top:8px}
</style></head><body>
<h1>第二步细节续练 · 候选听感页</h1>
<p class="sub">A=原音；B=真实特征→③；D=当前新②→③基线；候选=本次续练。所有音频内嵌，断网可播放。指标分开报告，不合成总分。</p>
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
    path = out / "index.html"
    path.write_text(template.replace("__DATA__", payload), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    out = args.out.resolve()
    data = json.loads((out / "tracks.json").read_text(encoding="utf-8"))
    cases = data["cases"]
    if not cases:
        raise SystemExit("no cases")

    speaker = Speaker()
    with tempfile.TemporaryDirectory(prefix="detail-eval-speaker-", dir="/tmp") as temporary:
        temporary_path = Path(temporary)
        for case in cases:
            for key in TRACK_ORDER:
                track = case["tracks"][key]
                path = out / track["audio"]
                if track.get("speaker_cosine") is None:
                    track["speaker_cosine"] = speaker.cosine(path, temporary_path)
            print(json.dumps({"scored": case["case_id"]}, ensure_ascii=False), flush=True)

    write_jsonl(out / "metrics.jsonl", cases)
    summary = summarize(cases)
    write_json(out / "summary.json", summary)
    write_json(out / "tracks.json", {"cases": cases})
    page = build_page(out, cases)
    result = {"status": "completed", "exit_code": 0, "n_cases": len(cases), "page": str(page), "summary": summary}
    write_json(out / "exit.json", result)
    print(json.dumps({"FINALIZED": True, "n_cases": len(cases), "page": str(page)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
