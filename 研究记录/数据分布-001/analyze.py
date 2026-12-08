#!/usr/bin/env python3
"""统计第③步训练/验证/评测清单的分布。只读，不写服务器文件。"""

from __future__ import annotations

import json
import re
import statistics as st
from collections import Counter, defaultdict

TRAIN = "/data/wsl/语音信息合成/实验/还原训练数据-机筛-002/full-train.jsonl"
DEV = "/data/wsl/语音信息合成/实验/还原训练数据-001/dev.jsonl"
CASES = "/data/wsl/语音信息合成/实验/整句续练对照-001/cases.jsonl"

BINS = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 12), (12, 20), (20, 10**9)]
BIN_NAMES = ["<1s", "1–2s", "2–3s", "3–5s", "5–8s", "8–12s", "12–20s", "≥20s"]


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def summarize(rows: list[dict], label: str) -> dict:
    durations = [float(row["duration_s"]) for row in rows]
    chars = [len(row.get("text", "")) for row in rows if row.get("text")]
    strip = lambda text: re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text)
    chars_clean = [len(strip(row.get("text", ""))) for row in rows if row.get("text")]
    has_text = bool(chars)
    total = sum(durations)
    out = {
        "label": label,
        "clips": len(rows),
        "total_seconds": round(total, 3),
        "total_hours": round(total / 3600, 3),
        "duration_s": {
            "mean": round(st.mean(durations), 3),
            "min": round(min(durations), 3),
            "p1": round(pct(durations, 0.01), 3),
            "p5": round(pct(durations, 0.05), 3),
            "p10": round(pct(durations, 0.10), 3),
            "p25": round(pct(durations, 0.25), 3),
            "median": round(pct(durations, 0.50), 3),
            "p75": round(pct(durations, 0.75), 3),
            "p90": round(pct(durations, 0.90), 3),
            "p95": round(pct(durations, 0.95), 3),
            "p99": round(pct(durations, 0.99), 3),
            "max": round(max(durations), 3),
        },
        "chars": ({
            "total": sum(chars),
            "mean": round(st.mean(chars), 2),
            "median": pct(chars, 0.50),
            "p90": pct(chars, 0.90),
            "p99": pct(chars, 0.99),
            "max": max(chars),
        } if has_text else None),
        "chars_nopunct": ({
            "total": sum(chars_clean),
            "mean": round(st.mean(chars_clean), 2),
            "median": pct(chars_clean, 0.50),
            "p90": pct(chars_clean, 0.90),
            "p99": pct(chars_clean, 0.99),
            "max": max(chars_clean),
        } if has_text else None),
        "chars_per_second": round(sum(chars) / total, 3) if (total and has_text) else None,
    }
    histogram = []
    for (lo, hi), name in zip(BINS, BIN_NAMES):
        selected = [d for d in durations if lo <= d < hi]
        histogram.append(
            {
                "bin": name,
                "clips": len(selected),
                "clip_share": round(len(selected) / len(durations), 4),
                "seconds": round(sum(selected), 1),
                "duration_share": round(sum(selected) / total, 4),
            }
        )
    out["histogram"] = histogram
    return out


def session_stats(rows: list[dict]) -> dict:
    counts: dict[str, int] = defaultdict(int)
    seconds: dict[str, float] = defaultdict(float)
    for row in rows:
        source = row["source"]
        counts[source] += 1
        seconds[source] += float(row["duration_s"])
    per_count = list(counts.values())
    per_seconds = list(seconds.values())
    top = sorted(seconds.items(), key=lambda item: item[1], reverse=True)[:10]
    return {
        "sessions": len(counts),
        "clips_per_session": {
            "min": min(per_count),
            "median": pct(per_count, 0.5),
            "p90": pct(per_count, 0.9),
            "max": max(per_count),
            "mean": round(st.mean(per_count), 1),
        },
        "seconds_per_session": {
            "min": round(min(per_seconds), 1),
            "median": round(pct(per_seconds, 0.5), 1),
            "p90": round(pct(per_seconds, 0.9), 1),
            "max": round(max(per_seconds), 1),
            "mean": round(st.mean(per_seconds), 1),
        },
        "top10_by_seconds": [
            {"source": source, "clips": counts[source], "seconds": round(value, 1)}
            for source, value in top
        ],
    }


def year_stats(rows: list[dict]) -> list[dict]:
    counts: dict[str, int] = defaultdict(int)
    seconds: dict[str, float] = defaultdict(float)
    for row in rows:
        source = row["source"]
        year = source[:4] if source[:4].isdigit() else "unknown"
        counts[year] += 1
        seconds[year] += float(row["duration_s"])
    total = sum(seconds.values())
    return [
        {"year": year, "clips": counts[year], "seconds": round(seconds[year], 1),
         "clip_share": round(counts[year] / len(rows), 4),
         "duration_share": round(seconds[year] / total, 4)}
        for year in sorted(counts)
    ]


def main() -> None:
    train = load(TRAIN)
    dev = load(DEV)
    cases = load(CASES)

    result = {
        "train": summarize(train, "train"),
        "dev": summarize(dev, "valid"),
        "eval": summarize(cases, "eval"),
        "train_sessions": session_stats(train),
        "train_years": year_stats(train),
        "music_evidence": dict(Counter(row.get("music_evidence", "") for row in train)),
        "unique_pcm_sha256": len({row.get("pcm_sha256") for row in train}),
        "unique_audio_paths": len({row.get("audio") for row in train}),
        "dev_rows": [
            {
                "segment_id": row.get("segment_id"),
                "source": row.get("source"),
                "duration_s": row.get("duration_s"),
                "chars": len(row.get("text", "")),
                "text": row.get("text"),
                "audio": row.get("audio"),
            }
            for row in dev
        ],
        "eval_rows": [
            {
                "id": row.get("id"),
                "source": row.get("source"),
                "duration_s": row.get("duration_s"),
                "chars": len(row.get("text", "")),
                "text": row.get("text"),
            }
            for row in cases
        ],
        "overlap": {
            "train_dev_pcm": len({r.get("pcm_sha256") for r in train} & {r.get("pcm_sha256") for r in dev}),
            "train_eval_pcm": len({r.get("pcm_sha256") for r in train} & {r.get("pcm_sha256") for r in cases}),
            "train_dev_sessions": len({r["source"] for r in train} & {r["source"] for r in dev}),
            "train_eval_sessions": len({r["source"] for r in train} & {r["source"] for r in cases}),
        },
        "ratios": {
            "clips_train_vs_dev": f"{len(train)}:{len(dev)}",
            "clips_train_vs_eval": f"{len(train)}:{len(cases)}",
            "duration_train_vs_dev": f"{sum(float(r['duration_s']) for r in train):.1f}:{sum(float(r['duration_s']) for r in dev):.1f}",
            "duration_train_vs_eval": f"{sum(float(r['duration_s']) for r in train):.1f}:{sum(float(r['duration_s']) for r in cases):.1f}",
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
