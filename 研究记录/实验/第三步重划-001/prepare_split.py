#!/usr/bin/env python3
"""Build source-disjoint 90:7:3 splits for stage 3.

Every original recording (``source``) belongs to exactly one split.  The
full pool is split first; the 1-hour and 0.5-hour subsets are sampled from
the full *training* sources only and then split again with the same ratio.

This script only reads the frozen manifest and writes new manifests inside
this experiment directory.  It does not touch existing data, weights or
runs.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

TARGETS = {"train": 0.90, "valid": 0.07, "test": 0.03}
FULL_SEED = 20261206
SUBSET_SEEDS = {"1h": 11, "0.5h": 12}
SUBSET_SECONDS = {"1h": 3600.0, "0.5h": 1800.0}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path}: empty manifest")
    for row in rows:
        for key in ("audio", "source", "duration_s"):
            if key not in row:
                raise ValueError(f"{path}: row missing {key}")
    return rows


def group(rows: list[dict]) -> tuple[dict[str, list[dict]], dict[str, float]]:
    by_source: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(row)
    return by_source, {source: sum(item["duration_s"] for item in items) for source, items in by_source.items()}


def assign_sources(sources: list[str], durations: dict[str, float], total: float) -> dict[str, str]:
    """Greedy source-level assignment with random order and largest-first placement."""
    rng = random.Random(FULL_SEED)
    ordered = list(sources)
    rng.shuffle(ordered)
    ordered.sort(key=lambda source: -durations[source])
    used = {split: 0.0 for split in TARGETS}
    assigned: dict[str, str] = {}
    for source in ordered:
        split = max(
            TARGETS,
            key=lambda name: (TARGETS[name] * total - used[name]) / (TARGETS[name] * total),
        )
        assigned[source] = split
        used[split] += durations[source]
    return assigned


def pick_subset(pool: list[str], durations: dict[str, float], seconds: float, seed: int) -> tuple[list[str], float]:
    rng = random.Random(seed)
    shuffled = list(pool)
    rng.shuffle(shuffled)
    chosen: list[str] = []
    total = 0.0
    for source in shuffled:
        if total + durations[source] <= seconds * 1.01:
            chosen.append(source)
            total += durations[source]
        if total >= seconds * 0.99:
            break
    if not chosen:
        raise ValueError("subset selection produced no sources")
    return chosen, total


def split_subset(sources: list[str], durations: dict[str, float], total: float, seed: int) -> dict[str, list[str]]:
    """Choose val/test sources by search so the 7/3 duration targets are met."""
    best: tuple[float, float, float, list[str], list[str]] | None = None
    for attempt in range(20000):
        rng = random.Random(seed + attempt)
        n_test = rng.randint(1, 3)
        n_valid = rng.randint(1, 3)
        if n_test + n_valid >= len(sources):
            continue
        picked = rng.sample(sources, n_test + n_valid)
        test = picked[:n_test]
        valid = picked[n_test:]
        test_seconds = sum(durations[source] for source in test)
        valid_seconds = sum(durations[source] for source in valid)
        error = abs(test_seconds / total - TARGETS["test"]) + abs(valid_seconds / total - TARGETS["valid"])
        if best is None or error < best[0]:
            best = (error, test_seconds, valid_seconds, test, valid)
    if best is None:
        raise ValueError("could not find a subset val/test combination")
    _, _, _, test, valid = best
    reserved = set(test) | set(valid)
    train = [source for source in sources if source not in reserved]
    return {"train": train, "valid": valid, "test": test}


def write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def stats(rows: list[dict], durations: dict[str, float], sources: list[str]) -> dict:
    values = sorted(row["duration_s"] for row in rows)
    total = sum(values)
    return {
        "sources": len(sources),
        "clips": len(rows),
        "seconds": round(total, 3),
        "hours": round(total / 3600.0, 4),
        "median_s": round(values[len(values) // 2], 3),
        "p10_s": round(values[int(0.10 * (len(values) - 1))], 3),
        "p90_s": round(values[int(0.90 * (len(values) - 1))], 3),
        "under_3s": round(sum(value < 3 for value in values) / len(values), 4),
        "between_3_5s": round(sum(3 <= value < 5 for value in values) / len(values), 4),
        "between_5_8s": round(sum(5 <= value < 8 for value in values) / len(values), 4),
        "between_8_12s": round(sum(8 <= value < 12 for value in values) / len(values), 4),
        "audio_paths": len({row["audio"] for row in rows}),
        "pcm_hashes": len({row.get("pcm_sha256", row["audio"]) for row in rows}),
    }


def write_split(root: Path, name: str, rows: list[dict], by_source: dict[str, list[dict]],
                durations: dict[str, float], assignment: dict[str, str]) -> dict:
    result = {}
    for split in ("train", "valid", "test"):
        sources = [source for source, target in assignment.items() if target == split]
        selected = [row for source in sources for row in by_source[source]]
        path = root / f"{name}-{split}.jsonl"
        write_manifest(path, selected)
        result[split] = stats(selected, durations, sources) | {"manifest": str(path), "sha256": digest(path)}
    return result


def stratified_valid_select(root: Path, rows: list[dict], count: int = 256, seed: int = 20261206) -> dict:
    bins = [(0.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 12.0)]
    buckets = {index: [] for index in range(len(bins))}
    for row in rows:
        for index, (low, high) in enumerate(bins):
            if low <= row["duration_s"] < high:
                buckets[index].append(row)
                break
    total = sum(len(bucket) for bucket in buckets.values())
    rng = random.Random(seed)
    selected: list[dict] = []
    for index, bucket in buckets.items():
        quota = max(1, round(count * len(bucket) / total))
        selected.extend(rng.sample(bucket, min(quota, len(bucket))))
    rng.shuffle(selected)
    selected = selected[:count]
    path = root / "full-valid-select.jsonl"
    write_manifest(path, selected)
    return stats(selected, {}, sorted({row["source"] for row in selected})) | {
        "manifest": str(path), "sha256": digest(path), "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    full = args.full.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, mode=0o700)

    rows = load_rows(full)
    by_source, durations = group(rows)
    total = sum(durations.values())
    assignment = assign_sources(list(durations), durations, total)
    summary: dict = {"full": write_split(out, "full", rows, by_source, durations, assignment)}

    train_sources = [source for source, split in assignment.items() if split == "train"]
    for name, seconds in SUBSET_SECONDS.items():
        seed = SUBSET_SEEDS[name]
        chosen, chosen_total = pick_subset(train_sources, durations, seconds, seed)
        subset = split_subset(chosen, durations, chosen_total, seed)
        subset_assignment = {source: split for split, sources in subset.items() for source in sources}
        summary[name] = write_split(out, name, rows, by_source, durations, subset_assignment)
        summary[name]["selected_seconds"] = round(chosen_total, 3)
        summary[name]["seed"] = seed

    summary["full-valid-select"] = stratified_valid_select(
        out, load_rows(Path(summary["full"]["valid"]["manifest"]))
    )
    summary["full_manifest_sha256"] = digest(full)
    summary["full_clips"] = len(rows)
    summary["full_sources"] = len(durations)
    summary["full_hours"] = round(total / 3600.0, 4)
    summary["targets"] = TARGETS
    summary["full_seed"] = FULL_SEED
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    for name in ("full", "1h", "0.5h"):
        print(name, {split: summary[name][split]["clips"] for split in ("train", "valid", "test")},
              {split: summary[name][split]["seconds"] for split in ("train", "valid", "test")}, flush=True)
    print("valid-select", summary["full-valid-select"]["clips"], summary["full-valid-select"]["seconds"], flush=True)


if __name__ == "__main__":
    main()
