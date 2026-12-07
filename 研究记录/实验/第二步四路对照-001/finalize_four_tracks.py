#!/usr/bin/env python3
"""Add CAM++ speaker scores to the rendered four-track output and build pages."""

from __future__ import annotations

import argparse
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
    "C_old_text": "C 旧②→③",
    "D_new_text": "D 新②→③",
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
            "label": TRACKS[key],
            "n": len(rows),
            "speaker_cosine_median": median([row["speaker_cosine"] for row in rows]),
            "speaker_cosine_mean": mean([row["speaker_cosine"] for row in rows]),
            "duration_dev_s_median": median([row["duration_dev_s"] for row in rows]),
            "duration_dev_ratio_median": median([row["duration_dev_ratio"] for row in rows]),
            "pause_count_median": median([row["pause_count"] for row in rows]),
            "pause_count_mean": mean([row["pause_count"] for row in rows]),
            "longest_pause_s_median": median([row["longest_pause_s"] for row in rows]),
            "pause_ratio_median": median([row["pause_ratio"] for row in rows]),
            "pause_count_200ms_median": median([row["pause_count_200ms"] for row in rows]),
            "longest_pause_200ms_s_median": median([row["longest_pause_200ms_s"] for row in rows]),
            "pause_ratio_200ms_median": median([row["pause_ratio_200ms"] for row in rows]),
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


def build_pages(out: Path, cases: list[dict], seed: int) -> dict:
    showcase = out / "showcase"
    blind = out / "blind"
    private = out / "private"
    for directory in (showcase, blind, blind / "audio", private):
        directory.mkdir(mode=0o700, exist_ok=False)

    showcase_rows = []
    for case in cases:
        rows = []
        for key in TRACK_ORDER:
            track = case["tracks"][key]
            rows.append(
                "<tr>"
                f"<td>{html.escape(TRACKS[key])}</td>"
                f'<td><audio controls preload="none" src="../{html.escape(track["audio"])}"></audio></td>'
                f"<td>{track['speaker_cosine']:.3f}</td>"
                f"<td>{track['duration_s']:.3f}</td>"
                f"<td>{track['duration_dev_s']:+.3f} s ({track['duration_dev_ratio']:+.1%})</td>"
                f"<td>{track['pause_count']}</td>"
                f"<td>{track['longest_pause_s']:.2f} s</td>"
                f"<td>{track['pause_ratio']:.1%}</td>"
                "</tr>"
            )
        showcase_rows.append(
            "<section>"
            f"<h2>{html.escape(case['case_id'])} · {html.escape(case['source'])}</h2>"
            f"<p class=\"text\">参考文字：{html.escape(case['text'])}</p>"
            "<table><thead><tr><th>轨</th><th>试听</th><th>声纹余弦</th><th>时长 s</th>"
            "<th>时长偏差</th><th>停顿次数</th><th>最长停顿</th><th>停顿占比</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></section>"
        )
    showcase_html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第二步四路对照 · 标注版</title>
<style>
body{{font-family:system-ui,-apple-system,"Noto Sans SC",sans-serif;max-width:1180px;margin:24px auto;padding:0 16px;line-height:1.5;color:#222}}
h1{{font-size:24px}} h2{{font-size:17px;margin:28px 0 8px}} .text{{background:#f5f5f5;padding:10px 12px;border-radius:6px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{border:1px solid #ddd;padding:7px 8px;text-align:left;vertical-align:middle}}
th{{background:#fafafa}} audio{{height:32px;width:260px}}
.note{{color:#555;font-size:13px}}
</style></head><body>
<h1>第二步四路对照 · 标注版</h1>
<p class="note">A=原音；B=真实特征→③；C=旧②→③；D=新②→③。指标分开报告，不合成总分。停顿为去首尾静音后的内部停顿（≥100 ms）。</p>
{''.join(showcase_rows)}
</body></html>
"""
    (showcase / "index.html").write_text(showcase_html, encoding="utf-8")

    rng = random.Random(seed)
    answers = {"seed": seed, "cases": {}}
    blind_rows = []
    for case in cases:
        order = TRACK_ORDER[:]
        rng.shuffle(order)
        mapping = {}
        rows = []
        for index, key in enumerate(order, 1):
            label = f"P{index:02d}"
            mapping[label] = key
            source = out / case["tracks"][key]["audio"]
            target = blind / "audio" / f"{case['case_id']}-{label}.wav"
            shutil.copyfile(source, target)
            rows.append(
                "<tr>"
                f"<td>{label}</td>"
                f'<td><audio controls preload="none" src="audio/{html.escape(case["case_id"])}-{label}.wav"></audio></td>'
                '<td><input type="number" min="1" max="5" step="1" aria-label="评分"></td>'
                '<td><input type="text" aria-label="备注"></td>'
                "</tr>"
            )
        answers["cases"][case["case_id"]] = mapping
        blind_rows.append(
            "<section>"
            f"<h2>{html.escape(case['case_id'])}</h2>"
            f"<p class=\"text\">参考文字：{html.escape(case['text'])}</p>"
            "<table><thead><tr><th>编号</th><th>试听</th><th>评分 1–5</th><th>备注</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></section>"
        )
    blind_html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第二步四路盲听</title>
<style>
body{{font-family:system-ui,-apple-system,"Noto Sans SC",sans-serif;max-width:980px;margin:24px auto;padding:0 16px;line-height:1.5;color:#222}}
h1{{font-size:24px}} h2{{font-size:17px;margin:28px 0 8px}} .text{{background:#f5f5f5;padding:10px 12px;border-radius:6px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{border:1px solid #ddd;padding:7px 8px;text-align:left;vertical-align:middle}}
th{{background:#fafafa}} audio{{height:32px;width:300px}} input[type=number]{{width:64px}} input[type=text]{{width:100%}}
.note{{color:#555;font-size:13px}}
</style></head><body>
<h1>第二步四路盲听</h1>
<p class="note">每段四轨随机排序，P 编号与轨身份无关。先填表，再看 <code>private/</code> 答案。只把本目录交给听评人。</p>
{''.join(blind_rows)}
</body></html>
"""
    (blind / "index.html").write_text(blind_html, encoding="utf-8")

    write_json(private / "answers.json", answers)
    with (private / "答案.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        stream.write("case_id,P01,P02,P03,P04\n")
        for case in cases:
            mapping = answers["cases"][case["case_id"]]
            stream.write(case["case_id"] + "," + ",".join(mapping[f"P{i:02d}"] for i in range(1, 5)) + "\n")
    with (blind / "评分表.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        stream.write("case_id,P01,P02,P03,P04,备注\n")
        for case in cases:
            stream.write(case["case_id"] + ",,,,,\n")
    return {"seed": seed, "showcase": str(showcase / "index.html"), "blind": str(blind / "index.html"),
            "private": str(private / "answers.json")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    os.umask(0o077)
    out = args.out.resolve()
    raw = json.loads((out / "tracks_raw.json").read_text(encoding="utf-8"))
    cases = raw["cases"]
    if not cases:
        raise SystemExit("no rendered cases")

    speaker = Speaker()
    with tempfile.TemporaryDirectory(prefix="four-track-speaker-", dir="/tmp") as temporary:
        temporary_path = Path(temporary)
        for case in cases:
            for key in TRACK_ORDER:
                track = case["tracks"][key]
                path = out / track["audio"]
                if track.get("speaker_cosine") is None:
                    track["speaker_cosine"] = speaker.cosine(path, temporary_path)
            print(json.dumps({"scored": case["case_id"], "source": case["source"]}, ensure_ascii=False), flush=True)

    write_jsonl(out / "metrics.jsonl", cases)
    summary = summarize(cases)
    write_json(out / "summary.json", summary)
    write_json(out / "tracks.json", {"cases": cases})
    pages = build_pages(out, cases, args.seed)
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    protocol["status"] = "completed"
    protocol["finalized_at"] = utcnow()
    protocol["speaker_scored"] = True
    write_json(out / "protocol.json", protocol)
    result = {
        "status": "completed",
        "exit_code": 0,
        "n_cases": len(cases),
        "pages": pages,
        "summary": summary,
    }
    write_json(out / "exit.json", result)
    print(json.dumps({"FINALIZED": True, "n_cases": len(cases), "pages": pages}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
