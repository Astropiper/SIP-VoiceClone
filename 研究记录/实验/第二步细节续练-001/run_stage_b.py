#!/usr/bin/env python3
"""Run Stage B in 2k-step chunks and stop when the feature gates are met."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/data/wsl/语音信息合成")
CODE = Path(__file__).resolve().parent
HERE = CODE.parent
DATA = ROOT / "实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt"
INIT = ROOT / "实验/新二续练-T23-001/coverage-expanded/text-06000.pt"
START = HERE / "flow-2k/text-02000.pt"
OUT_ROOT = HERE
CHUNK_STEPS = 2000
MAX_TOTAL = 12000
GATES = {
    "var_ratio": 0.85,
    "delta_ratio": 0.90,
    "delta_ratio_max": 1.10,
    "cos_interp": 0.30,
    "mse_interp_max": 0.09,
    "duration_ratio": 0.90,
}


def run(command, log_path):
    with log_path.open("ab") as log:
        log.write(("\n$ " + " ".join(map(str, command)) + "\n").encode("utf-8"))
        log.flush()
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode


def check(summary_path):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    median = summary["median"]
    passed = {
        "var_ratio": median["var_ratio"] >= GATES["var_ratio"],
        "delta_ratio": GATES["delta_ratio"] <= median["delta_ratio"] <= GATES["delta_ratio_max"],
        "cos_interp": median["cos_interp"] >= GATES["cos_interp"],
        "mse_interp": median["mse_interp"] <= GATES["mse_interp_max"],
        "duration_ratio": median["duration_ratio"] >= GATES["duration_ratio"],
        "hit_limit": summary["hit_limit"] == 0,
        "unknown_tokens": summary["unknown_tokens"] == 0,
    }
    return summary, passed, all(passed.values())


def main() -> int:
    log_path = OUT_ROOT / "stage-b.log"
    progress_path = OUT_ROOT / "stage-b-progress.json"
    progress = {"start": str(START), "chunks": [], "gates": GATES, "status": "running"}
    current = START
    total = 2000
    for chunk in range(1, 6):
        target = min(total + CHUNK_STEPS, MAX_TOTAL)
        out = OUT_ROOT / f"flow-{target // 1000}k"
        if out.exists():
            checkpoint = out / f"text-{CHUNK_STEPS:05d}.pt"
        else:
            command = [
                sys.executable, "-B", "-u", str(CODE / "train_fullrank_flow.py"),
                "--data", str(DATA), "--init", str(INIT), "--resume", str(current),
                "--out", str(out), "--steps", str(CHUNK_STEPS), "--save-every", "1000",
                "--seconds", "3600", "--device", "cuda", "--field-width", "768", "--lr", "2e-4",
            ]
            code = run(command, log_path)
            progress["chunks"].append({"target": target, "train_exit": code, "out": str(out)})
            progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if code != 0:
                progress["status"] = "train_failed"
                progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return 1
            checkpoint = out / f"text-{CHUNK_STEPS:05d}.pt"
        feature_json = out / "features.json"
        command = [
            sys.executable, "-B", "-u", str(CODE / "eval_features.py"),
            "--checkpoint", str(checkpoint), "--cache", str(DATA),
            "--out", str(feature_json), "--device", "cuda",
        ]
        code = run(command, log_path)
        summary_path = feature_json.with_name(feature_json.stem + "_summary.json")
        if code != 0 or not summary_path.is_file():
            progress["chunks"][-1].update({"eval_exit": code, "status": "eval_failed"})
            progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return 1
        summary, passed, done = check(summary_path)
        progress["chunks"][-1].update({
            "eval_exit": code,
            "checkpoint": str(checkpoint),
            "median": summary["median"],
            "passed": passed,
            "done": done,
        })
        progress["status"] = "gate_passed" if done else "running"
        progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"chunk": chunk, "target": target, "median": summary["median"], "passed": passed, "done": done},
                         ensure_ascii=False), flush=True)
        if done:
            progress["best"] = str(checkpoint)
            break
        current = checkpoint
        total = target
    else:
        progress["status"] = "max_steps_reached"
        progress["best"] = str(current)

    best = Path(progress.get("best", current))
    audio_out = OUT_ROOT / "audio-b"
    if audio_out.exists():
        progress["audio"] = str(audio_out)
    else:
        command = [
            sys.executable, "-B", "-u", str(CODE / "eval_audio.py"),
            "--checkpoint", str(best), "--cache", str(DATA),
            "--out", str(audio_out), "--label", "B 全秩 flow", "--device", "cuda",
        ]
        code = run(command, log_path)
        progress["audio"] = str(audio_out)
        progress["audio_exit"] = code
    progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"STAGE_B_DONE": progress["status"], "best": str(best), "audio": str(audio_out)},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
