#!/usr/bin/env python3
"""Aggregate scored metrics into the numbers quoted in 结果.md."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BINS = ((0.0, 3.0, "under_3s"), (3.0, 5.0, "between_3_5s"),
        (5.0, 8.0, "between_5_8s"), (8.0, 12.0, "between_8_12s"),
        (12.0, float("inf"), "over_12s"))


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def aggregate(rows: list[dict]) -> dict:
    frames = sum(row["mel_frames"] for row in rows)
    values = sorted(row["mel_l1"] for row in rows)
    bins = {}
    for low, high, name in BINS:
        group = [row for row in rows if low <= row["duration_s"] < high]
        if not group:
            continue
        group_frames = sum(row["mel_frames"] for row in group)
        group_values = sorted(row["mel_l1"] for row in group)
        bins[name] = {
            "clips": len(group),
            "frame_weighted_mel_l1": round(sum(r["mel_l1"] * r["mel_frames"] for r in group) / group_frames, 6),
            "clip_median_mel_l1": group_values[len(group_values) // 2],
        }
    return {
        "clips": len(rows),
        "seconds": round(sum(row["duration_s"] for row in rows), 3),
        "frame_weighted_mel_l1": round(sum(r["mel_l1"] * r["mel_frames"] for r in rows) / frames, 6),
        "clip_mean_mel_l1": round(sum(values) / len(values), 6),
        "clip_median_mel_l1": values[len(values) // 2],
        "clip_p90_mel_l1": values[int(0.9 * (len(values) - 1))],
        "bins": bins,
    }


def main() -> None:
    new_rows = load(HERE / "score" / "new-full" / "metrics.jsonl")
    old_rows = load(HERE / "score" / "old-test" / "metrics.jsonl")
    select_paths = {json.loads(line)["audio"] for line in
                    (HERE / "split" / "full-valid-select.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}

    result = {
        "new": {
            "valid_all": aggregate([r for r in new_rows if r["split"] == "full-valid"]),
            "valid_clean": aggregate([r for r in new_rows if r["split"] == "full-valid"
                                      and r["path"] not in select_paths]),
            "valid_select": aggregate([r for r in new_rows if r["split"] == "full-valid"
                                       and r["path"] in select_paths]),
            "test": aggregate([r for r in new_rows if r["split"] == "full-test"]),
        },
        "old": {
            "test_in_sample": aggregate(old_rows),
        },
    }
    metrics = load(HERE / "runs" / "full" / "model" / "metrics.jsonl")
    validations = [row for row in metrics if row["split"] == "validation"]
    best = [row for row in validations if row.get("best_checkpoint")]
    trains = [row for row in metrics if row["split"] == "train"]
    result["run"] = {
        "last_update": trains[-1]["update"],
        "last_train_loss": trains[-1]["loss"],
        "validations": [
            {"update": row["update"], "loss": round(row["loss"], 6), "best": row.get("best_checkpoint", False)}
            for row in validations
        ],
        "best_update": best[-1]["update"] if best else None,
        "best_loss": best[-1]["loss"] if best else None,
        "best_count": len(best),
    }
    for name in ("1h", "0.5h"):
        rows = load(HERE / "runs" / name / "model" / "metrics.jsonl")
        vals = [row for row in rows if row["split"] == "validation"]
        wins = [row for row in vals if row.get("best_checkpoint")]
        result["run"][name] = {
            "last_update": rows[-1]["update"] if rows else None,
            "best_update": wins[-1]["update"] if wins else None,
            "best_loss": wins[-1]["loss"] if wins else None,
        }
    (HERE / "报告数据.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
