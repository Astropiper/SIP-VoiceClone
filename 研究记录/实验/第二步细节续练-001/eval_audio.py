#!/usr/bin/env python3
"""Render a candidate checkpoint next to A, B and the D baseline, with metrics and HTML."""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import math
import statistics
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path("/data/wsl/语音信息合成")
HERE = Path(__file__).resolve().parent
FOUR = ROOT / "实验/第二步四路对照-001"
sys.path[:0] = [
    str(HERE),
    str(FOUR / "code"),
    str(ROOT / "程序/SIP-VoiceClone"),
    str(ROOT / "程序/UCAS-Speech-Dataset"),
]
import run_four_tracks as rt  # noqa: E402
from tts.text import TextVocabulary, UNK_ID  # noqa: E402

CASES = ROOT / "实验/整句续练对照-001/cases.jsonl"
BASELINE_METRICS = FOUR / "metrics.jsonl"
BASELINE_AUDIO = FOUR / "audio"
CACHE = ROOT / "实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt"
TRACK_KEYS = ["A_original", "B_real_features", "D_baseline", "candidate"]
LABELS = {
    "A_original": "A 原音",
    "B_real_features": "B 真实特征→③",
    "D_baseline": "D 基线新②→③",
}


def chars(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c)[0] in "LN")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_candidate(checkpoint: Path, cache_path: Path, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    if state["cache_sha256"] != sha256_file(cache_path):
        raise SystemExit("checkpoint/cache mismatch")
    if "field_width" in state["config"]:
        from condition_model_fullrank import Config, Model
    else:
        from condition_model_detail import Config, Model
    model = Model(Config(**state["config"]), cache["center"], cache["scale"]).to(device).eval()
    model.load_state_dict(state["model"], strict=True)
    return model, TextVocabulary(cache["vocab"]), state


def feature_stats(prediction: torch.Tensor, target: torch.Tensor) -> dict:
    x = prediction.float()
    y = target.float()
    xc = x - x.mean(0, keepdim=True)
    yc = y - y.mean(0, keepdim=True)
    sx = torch.linalg.svdvals(xc)
    sy = torch.linalg.svdvals(yc)
    ex = sx**2
    ey = sy**2

    def participation(values):
        return float((values.sum() ** 2) / (values.square().sum() + 1e-12))

    def rank95(values):
        cumulative = torch.cumsum(values, 0) / values.sum()
        return int((cumulative < 0.95).sum() + 1)

    variance_x = x.var(0, unbiased=False)
    variance_y = y.var(0, unbiased=False)
    mask = variance_y > 1e-8
    var_ratio = float((variance_x[mask] / variance_y[mask]).mean())
    delta_x = x[1:] - x[:-1]
    delta_y = y[1:] - y[:-1]
    delta_ratio = float(delta_x.square().mean().sqrt() / (delta_y.square().mean().sqrt() + 1e-12))
    n = min(x.shape[0], y.shape[0])
    cos_trunc = float(torch.nn.functional.cosine_similarity(x[:n], y[:n], dim=-1).mean())
    xi = torch.nn.functional.interpolate(x.T.unsqueeze(0), size=y.shape[0], mode="linear", align_corners=False).squeeze(0).T
    cos_interp = float(torch.nn.functional.cosine_similarity(xi, y, dim=-1).mean())
    mse_interp = float((xi - y).square().mean())
    return {
        "frames": int(x.shape[0]),
        "true_frames": int(y.shape[0]),
        "duration_ratio": float(x.shape[0] / y.shape[0]),
        "rank_x": int(torch.linalg.matrix_rank(xc)),
        "rank_y": int(torch.linalg.matrix_rank(yc)),
        "pr_x": participation(ex),
        "pr_y": participation(ey),
        "rank95_x": rank95(ex),
        "rank95_y": rank95(ey),
        "var_ratio": var_ratio,
        "delta_ratio": delta_ratio,
        "cos_trunc": cos_trunc,
        "cos_interp": cos_interp,
        "mse_interp": mse_interp,
    }


def audio_metrics(path: Path, speaker, temporary: Path) -> dict:
    pause = rt.pause_metrics(path, rt.PAUSE_MIN_S)
    pause_alt = rt.pause_metrics(path, rt.PAUSE_MIN_S_ALT)
    rms, peak = rt.rms_peak(path)
    return {
        "duration_s": float(sf.info(str(path)).duration),
        "speaker_cosine": None if speaker is None else speaker.cosine(path, temporary),
        "pause_count": pause["pause_count"],
        "longest_pause_s": pause["longest_pause_s"],
        "pause_ratio": pause["pause_ratio"],
        "pause_count_200ms": pause_alt["pause_count"],
        "longest_pause_200ms_s": pause_alt["longest_pause_s"],
        "pause_ratio_200ms": pause_alt["pause_ratio"],
        "leading_silence_s": pause["leading_silence_s"],
        "trailing_silence_s": pause["trailing_silence_s"],
        "speech_span_s": pause["speech_span_s"],
        "rms_dbfs": rt.dbfs(rms),
        "peak_dbfs": rt.dbfs(peak),
        "silent": pause["silent"],
    }


def jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def median(values):
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(statistics.median(clean)) if clean else None


def build_html(out: Path, cases: list[dict], candidate_label: str) -> None:
    data_cases = []
    for case in cases:
        tracks = {}
        for key in TRACK_KEYS:
            track = case["tracks"][key]
            raw = (out / track["audio"]).read_bytes()
            tracks[key] = {
                "label": track["label"],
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
        data_cases.append({
            "case_id": case["case_id"],
            "source": case["source"],
            "text": case["text"],
            "tracks": tracks,
        })
    payload = json.dumps(jsonable({"cases": data_cases, "track_order": TRACK_KEYS}), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
body{font-family:system-ui,-apple-system,"Noto Sans SC",sans-serif;max-width:1220px;margin:24px auto;padding:0 16px;line-height:1.55;color:#1f2328;background:#f6f7f9}
h1{font-size:22px;margin:0 0 6px} .sub{color:#57606a;font-size:13px;margin:0 0 16px}
.case{background:#fff;border:1px solid #d8dee4;border-radius:10px;padding:14px 16px;margin:0 0 16px}
.case h2{font-size:17px;margin:0 0 6px}.meta{color:#6e7781;font-size:13px;font-weight:400;margin-left:8px}
.text{background:#f6f8fa;border-radius:7px;padding:9px 11px;font-size:14px;margin:0 0 10px}
.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13.5px;min-width:900px}
th,td{border:1px solid #e1e6eb;padding:7px 8px;text-align:left;vertical-align:middle}th{background:#f6f8fa;white-space:nowrap}
audio{height:34px;width:300px;max-width:100%}.num{font-variant-numeric:tabular-nums;white-space:nowrap}.warn{color:#b42318;font-weight:600}
.note{color:#57606a;font-size:12.5px;margin-top:8px}
</style></head><body>
<h1>__TITLE__</h1>
<p class="sub">A=原音；B=真实特征→③；D=当前新②→③基线；候选=__CANDIDATE__。所有音频已内嵌，断网可播放。指标分开报告，不合成总分。</p>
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
    page = (template.replace("__TITLE__", f"第二步细节续练 · {candidate_label}")
            .replace("__CANDIDATE__", html.escape(candidate_label))
            .replace("__DATA__", payload))
    (out / "index.html").write_text(page, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="候选")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-speaker", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    audio_dir = args.out / "audio"
    audio_dir.mkdir(mode=0o700)

    model, vocab, state = load_candidate(args.checkpoint, args.cache, device)
    arm = state.get("arm", "direct")
    hub = rt.LayerEncoder(rt.load_hubert(rt.HUBERT, device), 12)
    decoder_state = rt.load_checkpoint(rt.DECODER, "train-mel")
    decoder = rt.MelDecoder(rt.MelDecoderConfig(**decoder_state["model_config"])).to(device).eval().requires_grad_(False)
    decoder.load_state_dict(decoder_state["model"], strict=True)
    vocoder = rt.load_vocos().to(device)
    speaker = None if args.skip_speaker else rt.Speaker()

    baseline = {}
    for line in BASELINE_METRICS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            baseline[row["case_id"]] = row
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        cases = cases[: args.limit]

    rows = []
    with tempfile.TemporaryDirectory(prefix="detail-eval-", dir="/tmp") as temporary:
        temporary_path = Path(temporary)
        for index, case in enumerate(cases, 1):
            case_id = f"{index:04d}"
            source = Path(case["audio"])
            if sha256_file(source) != case["sha256"]:
                raise SystemExit(f"{case_id}: source digest changed")
            baseline_row = baseline[case_id]
            original_duration = baseline_row["duration_original_s"]
            wav16, _ = rt.load_clean_waveforms(source)
            with torch.inference_mode():
                true, length = hub(wav16.unsqueeze(0).to(device), torch.tensor([wav16.numel()], device=device))
                true = true[0, : int(length)].float()
                ids = vocab.encode(chars(case["text"]))
                tokens = torch.tensor([ids], device=device)
                features, frames, hit, durations, borrowed = model.generate(
                    tokens, torch.tensor([len(ids)], device=device), arm, cap=640
                )
                prediction = features[0, : int(frames)].float()
                candidate_path = audio_dir / f"{case_id}-candidate.wav"
                rt.render_features(decoder, vocoder, features, int(frames), candidate_path)
            stats = feature_stats(prediction, true)
            tracks = {}
            for key, source_suffix, target_suffix in [
                ("A_original", "A-original", "A-original"),
                ("B_real_features", "B-real-features", "B-real-features"),
                ("D_baseline", "D-new-text", "D-baseline"),
            ]:
                src = BASELINE_AUDIO / f"{case_id}-{source_suffix}.wav"
                dst = audio_dir / f"{case_id}-{target_suffix}.wav"
                dst.write_bytes(src.read_bytes())
                base_track = baseline_row["tracks"]["A_original" if key == "A_original" else "B_real_features" if key == "B_real_features" else "D_new_text"]
                tracks[key] = {
                    "label": LABELS[key],
                    "audio": str(dst.relative_to(args.out)),
                    "duration_s": base_track["duration_s"],
                    "duration_dev_s": base_track["duration_dev_s"],
                    "duration_dev_ratio": base_track["duration_dev_ratio"],
                    "speaker_cosine": base_track["speaker_cosine"],
                    "pause_count": base_track["pause_count"],
                    "longest_pause_s": base_track["longest_pause_s"],
                    "pause_ratio": base_track["pause_ratio"],
                    "notes": "",
                }
            metrics = audio_metrics(candidate_path, speaker, temporary_path)
            metrics.update({
                "label": args.label,
                "audio": str(candidate_path.relative_to(args.out)),
                "duration_dev_s": metrics["duration_s"] - original_duration,
                "duration_dev_ratio": (metrics["duration_s"] - original_duration) / original_duration,
                "hit_limit": bool(hit),
                "unknown_tokens": int(sum(token == UNK_ID for token in ids)),
                "text_tokens": len(ids),
                "feature_stats": stats,
                "notes": f"frames={frames}; var={stats['var_ratio']:.2f}; delta={stats['delta_ratio']:.2f}",
            })
            tracks["candidate"] = metrics
            rows.append({
                "case_id": case_id,
                "source": case["source"],
                "text": case["text"],
                "duration_original_s": original_duration,
                "tracks": tracks,
            })
            print(json.dumps({"case": case_id, "frames": int(frames), "duration": round(metrics["duration_s"], 3),
                              "var": round(stats["var_ratio"], 3), "delta": round(stats["delta_ratio"], 3),
                              "cos": round(stats["cos_interp"], 3),
                              "speaker": None if metrics["speaker_cosine"] is None else round(metrics["speaker_cosine"], 3)},
                             ensure_ascii=False), flush=True)

    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "label": args.label,
        "arm": arm,
        "cases": len(rows),
        "tracks": {},
    }
    for key in TRACK_KEYS:
        selected = [row["tracks"][key] for row in rows]
        summary["tracks"][key] = {
            "label": selected[0]["label"],
            "speaker_cosine_median": median([item["speaker_cosine"] for item in selected]),
            "duration_dev_ratio_median": median([item["duration_dev_ratio"] for item in selected]),
            "pause_count_median": median([item["pause_count"] for item in selected]),
            "longest_pause_s_median": median([item["longest_pause_s"] for item in selected]),
            "pause_ratio_median": median([item["pause_ratio"] for item in selected]),
            "total_duration_s": float(sum(item["duration_s"] for item in selected)),
        }
    summary["candidate_feature_median"] = {
        key: median([row["tracks"]["candidate"]["feature_stats"][key] for row in rows])
        for key in ("var_ratio", "delta_ratio", "pr_x", "rank95_x", "duration_ratio", "cos_interp", "mse_interp")
    }
    summary["candidate_hit_limit"] = sum(bool(row["tracks"]["candidate"]["hit_limit"]) for row in rows)
    summary["candidate_unknown_tokens"] = sum(int(row["tracks"]["candidate"]["unknown_tokens"]) for row in rows)
    (args.out / "metrics.jsonl").write_text(
        "".join(json.dumps(jsonable(row), ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    (args.out / "summary.json").write_text(json.dumps(jsonable(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out / "tracks.json").write_text(json.dumps(jsonable({"cases": rows}), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.skip_speaker:
        build_html(args.out, rows, args.label)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
