#!/usr/bin/env python3
"""Launch the four-track render on GPU 3, then score and build pages on CPU."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/data/wsl/语音信息合成")
IMAGE = "sha256:647d7bb04632b49ff12a9716856f087cfb8171f4f42d9d11f8f06b5c1c3399b4"
GPU_INDEX = 3
TIMEOUT_S = 900


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def gpu_uuid() -> str:
    devices = ET.fromstring(subprocess.check_output(["nvidia-smi", "-q", "-x"], timeout=20))
    gpu = devices.findall("gpu")[GPU_INDEX]
    uuid = gpu.findtext("uuid")
    used = int(gpu.findtext("fb_memory_usage/used").split()[0])
    util = int(gpu.findtext("utilization/gpu_util").split()[0])
    processes = gpu.findall("processes/process_info")
    if used > 64 or util > 1 or processes:
        raise SystemExit(f"GPU {GPU_INDEX} is not idle: used={used} MiB util={util}% processes={len(processes)}")
    return uuid


def command(out: Path, code: Path, limit: int) -> list[str]:
    mounts = [
        (ROOT / "程序/SIP-VoiceClone", "ro"),
        (ROOT / "程序/UCAS-Speech-Dataset", "ro"),
        (ROOT / "实验/扩量短训-001/packages", "ro"),
        (ROOT / "模型", "ro"),
        (ROOT / "实验/层与还原对照-001", "ro"),
        (ROOT / "实验/整句续练对照-001", "ro"),
        (ROOT / "实验/按字生成-T22-001", "ro"),
        (ROOT / "实验/新二续练-T23-001", "ro"),
        (ROOT / "实验/按字对齐-T22-7f3aC9-provenance", "ro"),
        (ROOT / "实验/第二步文字接续-PoBen5", "ro"),
        (ROOT / "实验/第二步开发试跑-YxdwIB", "ro"),
        (ROOT / "实验/训练数据扩量-001/gpu-runtime/site4", "/tf4", "ro"),
        (ROOT / "实验/训练数据扩量-001/gpu-runtime/site3", "/gpu-site", "ro"),
        (out, "rw"),
    ]
    if out not in code.parents:
        mounts.append((code, "ro"))
    args = [
        "docker", "run", "--rm", "--pull=never", "--network", "none", "--read-only",
        "--user", "1010:1010", "--cpus=8", "--memory=24g",
        "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777,size=2048m",
        "-e", "HOME=/tmp", "-e", "MODELSCOPE_CACHE=/tmp/modelscope", "-e", "TORCH_HOME=/tmp/torch",
        "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
        "-e", f"HF_HUB_CACHE={ROOT / '程序/SIP-VoiceClone/vocos-hf/hub'}",
        "-e", "PYTHONPATH=" + ":".join(map(str, (
            ROOT / "实验/扩量短训-001/packages",
            ROOT / "程序/SIP-VoiceClone",
            ROOT / "程序/UCAS-Speech-Dataset",
            "/tf4", "/gpu-site",
        ))),
        "--gpus", f"device={gpu_uuid()}",
        "-e", "CUDA_VISIBLE_DEVICES=0",
    ]
    for item in mounts:
        if len(item) == 2:
            path, mode = item
            args += ["-v", f"{path}:{path}:{mode}"]
        else:
            path, target, mode = item
            args += ["-v", f"{path}:{target}:{mode}"]
    args += [
        "-w", str(out),
        "--entrypoint", "/usr/bin/timeout", IMAGE,
        "--kill-after=15s", f"{TIMEOUT_S}s",
        "python3", "-B", "-u", str(code / "run_four_tracks.py"),
        "--out", str(out), "--device", "cuda", "--skip-speaker",
    ]
    if limit:
        args += ["--limit", str(limit)]
    return args


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    out = args.out.resolve()
    code = args.code.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "audio").exists() and not args.skip_render:
        raise SystemExit(f"refusing to overwrite existing audio: {out / 'audio'}")
    if not (code / "run_four_tracks.py").is_file() or not (code / "finalize_four_tracks.py").is_file():
        raise SystemExit(f"missing scripts under {code}")

    started = time.time()
    record = {"started_at": utcnow(), "out": str(out), "code": str(code), "image": IMAGE,
              "gpu_index": GPU_INDEX, "timeout_s": TIMEOUT_S, "limit": args.limit}
    if not args.skip_render:
        uuid = gpu_uuid()
        record["gpu_uuid"] = uuid
        cmd = command(out, code, args.limit)
        record["command"] = cmd
        write_json(out / "launch.json", record)
        print(json.dumps({"phase": "render", "gpu": uuid}, ensure_ascii=False), flush=True)
        with (out / "run.log").open("xb") as log:
            code_value = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        record["render_exit_code"] = code_value
        record["render_seconds"] = round(time.time() - started, 2)
        write_json(out / "launch.json", record)
        if code_value != 0:
            print((out / "run.log").read_text(encoding="utf-8", errors="replace")[-4000:], file=sys.stderr)
            raise SystemExit(f"render failed with exit code {code_value}")

    finalize_cmd = [
        str(ROOT / "runtime/voicedata-cpu/venv/bin/python"), "-B", "-u",
        str(code / "finalize_four_tracks.py"), "--out", str(out),
    ]
    record["finalize_command"] = finalize_cmd
    write_json(out / "launch.json", record)
    print(json.dumps({"phase": "finalize"}, ensure_ascii=False), flush=True)
    with (out / "finalize.log").open("xb") as log:
        finalize_code = subprocess.run(finalize_cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    record["finalize_exit_code"] = finalize_code
    record["seconds"] = round(time.time() - started, 2)
    record["finished_at"] = utcnow()
    write_json(out / "launch.json", record)
    if finalize_code != 0:
        print((out / "finalize.log").read_text(encoding="utf-8", errors="replace")[-4000:], file=sys.stderr)
        raise SystemExit(f"finalize failed with exit code {finalize_code}")

    exit_data = json.loads((out / "exit.json").read_text(encoding="utf-8"))
    metrics = [line for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    expected = args.limit or 9
    if exit_data.get("status") != "completed" or len(metrics) != expected:
        raise SystemExit(f"bad completion: status={exit_data.get('status')} metrics={len(metrics)} expected={expected}")
    if not summary.get("complete") and not args.limit:
        raise SystemExit("summary is not complete")
    for relative in ("showcase/index.html", "blind/index.html", "private/answers.json"):
        if not (out / relative).is_file():
            raise SystemExit(f"missing output: {relative}")
    print(json.dumps({"DONE": True, "seconds": record["seconds"], "metrics": len(metrics),
                      "summary": str(out / "summary.json")}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
