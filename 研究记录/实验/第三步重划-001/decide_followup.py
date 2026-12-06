#!/usr/bin/env python3
"""Apply the pre-registered +2 epoch gate and A/B decision rule."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_VALID = 0.504538
BASE_VALID_8_12 = 0.497386


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plus2() -> dict:
    summary = load(HERE / "score" / "plus2" / "summary.json")
    valid = summary["items"]["full-valid"]
    test = summary["items"]["full-test"]
    gate_valid = valid["frame_weighted_mel_l1"] <= BASE_VALID * 0.95
    gate_8_12 = valid["bins"]["between_8_12s"]["frame_weighted_mel_l1"] <= BASE_VALID_8_12 * 0.97
    return {
        "candidate": summary["checkpoint"],
        "candidate_update": summary["checkpoint_update"],
        "full_valid": valid["frame_weighted_mel_l1"],
        "full_valid_8_12": valid["bins"]["between_8_12s"]["frame_weighted_mel_l1"],
        "full_test": test["frame_weighted_mel_l1"],
        "gate_full_valid_5pct": gate_valid,
        "gate_8_12_3pct": gate_8_12,
        "accepted": gate_valid or gate_8_12,
    }


def ab() -> dict:
    new = load(HERE / "score" / "ab-select" / "summary.json")["items"]
    old = load(HERE / "score" / "ab-old2" / "summary.json")["items"]
    rows = {}
    for label in ("full-valid", "full-test"):
        a = new[label]["frame_weighted_mel_l1"]
        b = old[label]["frame_weighted_mel_l1"]
        rows[label] = {
            "select256": a, "old2": b,
            "relative_difference_select256_vs_old2": round((a - b) / b, 6),
        }
    wins_new = all(rows[label]["relative_difference_select256_vs_old2"] <= -0.01
                   for label in ("full-valid", "full-test"))
    wins_old = all(rows[label]["relative_difference_select256_vs_old2"] >= 0.01
                   for label in ("full-valid", "full-test"))
    verdict = "select256_better" if wins_new else "old2_better" if wins_old else "no_measurable_difference"
    return {"rows": rows, "verdict": verdict}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plus2", "ab"))
    args = parser.parse_args()
    result = plus2() if args.mode == "plus2" else ab()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
