#!/usr/bin/env python3
"""Validate the new splits and run a tiny CPU smoke of the unchanged trainer."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLIT = HERE / "split"
SUMMARY = json.loads((SPLIT / "summary.json").read_text(encoding="utf-8"))
ROOT = Path("/data/wsl/语音信息合成")
HUBERT = ROOT / "模型/chinese-hubert-base-fce03754"
MODEL_CONFIG = ROOT / "程序/SIP-VoiceClone/configs/model_config.json"


def fail(message: str) -> None:
    raise SystemExit(f"preflight failed: {message}")


def main() -> None:
    from tts.data import read_manifest, validate_disjoint_sources

    for name in ("full", "1h", "0.5h"):
        splits = {}
        for split in ("train", "valid", "test"):
            clips = read_manifest(SPLIT / f"{name}-{split}.jsonl")
            expected = SUMMARY[name][split]
            if len(clips) != expected["clips"]:
                fail(f"{name}-{split}: {len(clips)} clips, expected {expected['clips']}")
            if any(not clip.path.is_file() for clip in clips):
                fail(f"{name}-{split}: missing audio")
            splits[split] = clips
        validate_disjoint_sources(splits["train"], splits["valid"], splits["test"])

    valid_select = read_manifest(SPLIT / "full-valid-select.jsonl")
    if len(valid_select) != 256:
        fail(f"valid-select: {len(valid_select)} clips, expected 256")
    full_valid = {clip.path for clip in read_manifest(SPLIT / "full-valid.jsonl")}
    if any(clip.path not in full_valid for clip in valid_select):
        fail("valid-select contains a clip outside full-valid")

    smoke = HERE / "smoke"
    if smoke.exists():
        shutil.rmtree(smoke)
    smoke.mkdir(mode=0o700)
    train_clip = read_manifest(SPLIT / "full-train.jsonl")[0]
    valid_clip = valid_select[0]
    for filename, clip in (("train.jsonl", train_clip), ("valid.jsonl", valid_clip)):
        with (smoke / filename).open("x", encoding="utf-8") as stream:
            stream.write(json.dumps({"audio": str(clip.path), "source": clip.source,
                                     "text": clip.text}, ensure_ascii=False) + "\n")

    command = [
        sys.executable, "-B", "-u", "-m", "tts", "train-mel",
        "--device", "cpu",
        "--train-manifest", str(smoke / "train.jsonl"),
        "--valid-manifest", str(smoke / "valid.jsonl"),
        "--output-dir", str(smoke / "model"),
        "--model-config", str(MODEL_CONFIG),
        "--hubert-model-dir", str(HUBERT),
        "--updates", "2", "--batch-size", "1", "--accumulate", "1",
        "--lr", "0.0002", "--weight-decay", "0.01", "--seed", "0",
        "--workers", "0", "--log-every", "1", "--eval-every", "1", "--no-plot",
    ]
    subprocess.run(command, check=True)
    from tts.train import load_checkpoint
    checkpoint = load_checkpoint(smoke / "model" / "last.pt", "train-mel")
    if checkpoint["update"] != 2 or checkpoint.get("encoder_sha256") is None:
        fail("smoke checkpoint did not reach update 2")
    if not (smoke / "model" / "best.pt").is_file():
        fail("smoke run did not write best.pt")

    evidence = {
        "full": {split: SUMMARY["full"][split]["clips"] for split in ("train", "valid", "test")},
        "1h": {split: SUMMARY["1h"][split]["clips"] for split in ("train", "valid", "test")},
        "0.5h": {split: SUMMARY["0.5h"][split]["clips"] for split in ("train", "valid", "test")},
        "valid_select": 256,
        "smoke_updates": 2,
        "smoke_best": True,
    }
    (HERE / "preflight.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()
