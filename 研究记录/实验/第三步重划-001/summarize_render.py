#!/usr/bin/env python3
"""Aggregate render/summary.json files into one table with duration buckets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUCKETS = ("1-3s", "3-5s", "5-8s", "8-12s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-root", type=Path, default=HERE / "render")
    parser.add_argument("--runs", nargs="+", default=["1h", "0.5h", "old-best-on-new-test"])
    parser.add_argument("--output", type=Path, default=HERE / "aggregate.json")
    args = parser.parse_args()

    aggregate = {}
    for run in args.runs:
        summary_path = args.render_root / run / "summary.json"
        if not summary_path.is_file():
            raise SystemExit(f"missing {summary_path}")
        aggregate[run] = json.loads(summary_path.read_text())

    args.output.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n")

    lines = ["| 运行 | 分段 | 条数 | 中位 Mel L1 | 均值 | 最差 |", "|---|---|---:|---:|---:|---:|"]
    for run, splits in aggregate.items():
        for split, entry in splits.items():
            lines.append(
                f"| {run} | {split} | {entry['clips']} | {fmt(entry['median_mel_l1'])} | "
                f"{fmt(entry['mean_mel_l1'])} | {fmt(entry['worst'])} |"
            )
    lines += ["", "| 运行 | 分段 | 时长档 | 条数 | 中位 Mel L1 | 均值 |", "|---|---|---|---:|---:|---:|"]
    for run, splits in aggregate.items():
        for split, entry in splits.items():
            for bucket in BUCKETS:
                stats = entry["buckets"][bucket]
                lines.append(
                    f"| {run} | {split} | {bucket} | {stats['clips']} | "
                    f"{fmt(stats['median_mel_l1'])} | {fmt(stats['mean_mel_l1'])} |"
                )
    table = "\n".join(lines) + "\n"
    (args.output.parent / "汇总表.md").write_text(table, encoding="utf-8")
    print(table)


def fmt(value) -> str:
    return "—" if value is None else f"{value:.6f}"


if __name__ == "__main__":
    main()
