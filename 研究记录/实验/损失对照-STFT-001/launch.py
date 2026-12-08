#!/usr/bin/env python3
"""Launch one matched Mel-only vs Mel+STFT continuation from the 256-wide parent.

Modes:
  smoke  2 updates, 180 s container timeout
  run    4000 updates, 1800 s container timeout

One GPU only.  Picks an idle GPU at launch, records its UUID, and writes the
exact command and exit receipt.  Does not overwrite an existing run directory.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/data/wsl/语音信息合成")
EXP = ROOT / "实验/损失对照-STFT-001"
PARENT = ROOT / "实验/层与还原对照-001/runs/wide/last.pt"
PARENT_SHA = "e11ea519843d6339072b03046011fd57e8d7f77c7f62c9c081d0a01940beabed"
TRAIN = ROOT / "实验/还原训练数据-机筛-002/full-train.jsonl"
TRAIN_SHA = "015a95e6f143b517ff0aa2d3bb95c804b475690480dafb8a8c4c95e275d367bc"
VALID = ROOT / "实验/首轮-001/无配乐还原-001/dev.jsonl"
VALID_SHA = "3d23812040f08d81a5a7f7c16729ab380487dfa9b60f767a769538d8e3ee8977"
TRAIN_PAIR = ROOT / "实验/整句续练对照-001/train_pair.py"
IMAGE = "sha256:647d7bb04632b49ff12a9716856f087cfb8171f4f42d9d11f8f06b5c1c3399b4"
ENCODER = ROOT / "模型/chinese-hubert-base-fce03754"
PACKAGES = ROOT / "实验/扩量短训-001/packages"
SITE4 = ROOT / "实验/训练数据扩量-001/gpu-runtime/site4"
SITE3 = ROOT / "实验/训练数据扩量-001/gpu-runtime/site3"
AUDIO = ROOT / "实验/全库训练数据-001/train-A-all"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def pick_gpu() -> tuple[int, str]:
    query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=20,
    )
    rows = []
    for line in query.splitlines():
        index, uuid, used, util = [part.strip() for part in line.split(",")]
        rows.append((int(index), uuid, int(used), int(util)))
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
         "--format=csv,noheader,nounits"], text=True, timeout=20,
    )
    busy = {line.split(",")[0].strip() for line in apps.splitlines() if line.strip()}
    free = [row for row in rows if row[2] <= 4 and row[3] == 0 and row[1] not in busy]
    require(bool(free), "no idle GPU")
    # Prefer the lowest index; all listed GPUs are 5090s.
    free.sort()
    return free[0][0], free[0][1]


def build_command(mode: str, gpu_uuid: str, out: Path, timeout_s: int) -> list[str]:
    updates = 2 if mode == "smoke" else 4000
    command = [
        "docker", "run", "--rm", "--pull=never", "--network", "none", "--read-only",
        "--user", "1010:1010", "--cpus=4", "--memory=16g",
        "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777,size=512m",
        "--gpus", f"device={gpu_uuid}",
        "--label", "owner=wsl", "--label", "project=voice",
        "--label", f"run=loss-stft-001-{mode}",
        "--name", f"voice-loss-stft-001-{mode}",
        "-e", "LOGNAME=wsl", "-e", "CUDA_VISIBLE_DEVICES=0",
        "-e", "OMP_NUM_THREADS=4", "-e", "MKL_NUM_THREADS=4", "-e", "OPENBLAS_NUM_THREADS=4",
        "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
        "-e", f"HF_HUB_CACHE={ROOT}/程序/SIP-VoiceClone/vocos-hf/hub",
        "-e", f"PYTHONPATH={PACKAGES}:{ROOT}/程序/SIP-VoiceClone:/tf4:/gpu-site",
        "-v", f"{ROOT}/程序/SIP-VoiceClone:{ROOT}/程序/SIP-VoiceClone:ro",
        "-v", f"{PACKAGES}:{PACKAGES}:ro",
        "-v", f"{ENCODER}:{ENCODER}:ro",
        "-v", f"{ROOT}/实验/层与还原对照-001:{ROOT}/实验/层与还原对照-001:ro",
        "-v", f"{TRAIN}:{TRAIN}:ro",
        "-v", f"{AUDIO}:{AUDIO}:ro",
        "-v", f"{ROOT}/实验/首轮-001/无配乐还原-001:{ROOT}/实验/首轮-001/无配乐还原-001:ro",
        "-v", f"{TRAIN_PAIR}:{TRAIN_PAIR}:ro",
        "-v", f"{EXP}:{EXP}:rw",
        "-v", f"{SITE4}:/tf4:ro",
        "-v", f"{SITE3}:/gpu-site:ro",
        "-w", f"{ROOT}/程序/SIP-VoiceClone",
        "--entrypoint", "/usr/bin/timeout", IMAGE, "--kill-after=15s", f"{timeout_s}s",
        "python3", "-B", "-u", str(TRAIN_PAIR),
        "--parent-checkpoint", str(PARENT),
        "--parent-update", "24000",
        "--expect-parent-sha256", PARENT_SHA,
        "--encoder-dir", str(ENCODER),
        "--train-manifest", str(TRAIN),
        "--valid-manifest", str(VALID),
        "--output-dir", str(out),
        "--device", "cuda",
        "--updates", str(updates),
        "--batch-size", "2",
        "--seed", "24001",
        "--lr", "0.00005",
        "--stft-weight", "0.1",
        "--eval-every", "500",
        "--save-every", "1000",
        "--log-every", "100",
    ]
    return command


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "run"))
    args = parser.parse_args()
    EXP.mkdir(parents=True, exist_ok=True)
    out = EXP / ("smoke-001" if args.mode == "smoke" else "run-001")
    require(not out.exists(), f"output already exists: {out}")
    require(sha256_file(PARENT) == PARENT_SHA, "parent SHA-256 mismatch")
    require(sha256_file(TRAIN) == TRAIN_SHA, "train manifest SHA-256 mismatch")
    require(sha256_file(VALID) == VALID_SHA, "valid manifest SHA-256 mismatch")
    out.mkdir()
    gpu_index, gpu_uuid = pick_gpu()
    timeout_s = 180 if args.mode == "smoke" else 1800
    command = build_command(args.mode, gpu_uuid, out, timeout_s)
    record = {
        "mode": args.mode,
        "gpu_index": gpu_index,
        "gpu_uuid": gpu_uuid,
        "output": str(out),
        "timeout_s": timeout_s,
        "command": command,
        "started": dt.datetime.now(dt.timezone.utc).isoformat(),
        "parent_sha256": PARENT_SHA,
        "train_sha256": TRAIN_SHA,
        "valid_sha256": VALID_SHA,
    }
    (EXP / f"launch-{args.mode}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    log_path = EXP / f"{args.mode}.log"
    start = time.monotonic()
    with log_path.open("xb") as log:
        rc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    elapsed = time.monotonic() - start
    (EXP / f"exit-{args.mode}.json").write_text(
        json.dumps({"mode": args.mode, "rc": rc, "seconds": elapsed, "gpu_uuid": gpu_uuid},
                   ensure_ascii=False, indent=1), encoding="utf-8",
    )
    print(json.dumps({"mode": args.mode, "rc": rc, "seconds": round(elapsed, 2), "gpu": gpu_uuid,
                      "log": str(log_path)}, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
