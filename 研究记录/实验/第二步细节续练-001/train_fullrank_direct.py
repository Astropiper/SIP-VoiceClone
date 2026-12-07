#!/usr/bin/env python3
"""Full-rank direct text-to-HuBERT regression with temporal-detail losses.

The field is widened to 768 dimensions (same as the full-rank flow experiment),
but the generation arm stays `direct`, so text clarity should stay close to A
while the 192-d output bottleneck is removed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from condition_model_fullrank import Config, Model  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def atomic_save(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def batch(rows, indices, device):
    chosen = [rows[index] for index in indices]
    tokens = pad_sequence([row["tokens"] for row in chosen], batch_first=True).to(device)
    token_lengths = torch.tensor([len(row["tokens"]) for row in chosen], device=device)
    features = pad_sequence([row["features"].float() for row in chosen], batch_first=True).to(device)
    feature_lengths = torch.tensor([len(row["features"]) for row in chosen], device=device)
    durations = pad_sequence([row["durations"] for row in chosen], batch_first=True).to(device)
    return tokens, token_lengths, features, feature_lengths, durations


def indices_for(rows, step, seed, size):
    generator = random.Random(seed + step)
    anchor = generator.randrange(len(rows))
    candidates = generator.sample(range(len(rows)), min(36, len(rows)))
    return sorted(candidates, key=lambda index: abs(len(rows[index]["features"]) - len(rows[anchor]["features"])))[:size]


def save_checkpoint(path: Path, model, optimizer, step, cache, cache_hash, seed, steps, parent_sha, resume_sha, args):
    atomic_save(path, {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "arm": "direct",
        "config": asdict(model.config),
        "vocab": cache["vocab"],
        "contract": cache["contract"],
        "cache_sha256": cache_hash,
        "seed": seed,
        "schedule_steps": steps,
        "parent_sha256": parent_sha,
        "resume_from_sha256": resume_sha,
        "mode": "fullrank_direct_detail",
        "delta_weight": args.delta,
        "var_weight": args.var,
    })
    write_json(path.with_suffix(".json"), {"step": step, "sha256": sha256_file(path), "bytes": path.stat().st_size})


def load_warm_start(model, checkpoint: Path):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    target = model.state_dict()
    loaded, skipped = [], []
    for key, value in state["model"].items():
        if key in target and tuple(target[key].shape) == tuple(value.shape):
            target[key] = value
            loaded.append(key)
        else:
            skipped.append(key)
    model.load_state_dict(target, strict=True)
    return {
        "loaded": loaded,
        "skipped": skipped,
        "loaded_count": len(loaded),
        "skipped_count": len(skipped),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--field-width", type=int, default=768)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--delta", type=float, default=0.5)
    parser.add_argument("--var", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=27003)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seconds", type=float, default=3600)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    os.umask(0o077)
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    cache_hash = sha256_file(args.data)
    cache = torch.load(args.data, map_location="cpu", weights_only=True)
    init_sha = sha256_file(args.init)
    config = Config(vocab_size=len(cache["vocab"]), width=args.width, blocks=args.blocks,
                    acoustic_dim=768, field_width=args.field_width,
                    delta_weight=args.delta, var_weight=args.var)
    model = Model(config, cache["center"], cache["scale"]).to(device)
    warm = load_warm_start(model, args.init)
    resume_sha = None
    if args.resume:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if resume_state["cache_sha256"] != cache_hash:
            raise SystemExit("resume checkpoint/cache mismatch")
        if resume_state.get("arm") not in (None, "direct"):
            raise SystemExit("resume checkpoint is not a direct model")
        model.load_state_dict(resume_state["model"], strict=True)
        resume_sha = sha256_file(args.resume)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    write_json(args.out / "protocol.json", {
        "stage": "C_fullrank_direct_detail",
        "data": str(args.data),
        "data_sha256": cache_hash,
        "init": str(args.init),
        "init_sha256": init_sha,
        "resume": str(args.resume) if args.resume else None,
        "resume_sha256": resume_sha,
        "steps": args.steps,
        "lr": args.lr,
        "delta_weight": args.delta,
        "var_weight": args.var,
        "seed": args.seed,
        "device": str(device),
        "batch": 6,
        "rows": len(cache["rows"]),
        "config": asdict(config),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "warm_start": warm,
        "smoke": args.smoke,
    })

    started = time.monotonic()
    progress = {"status": "failed", "step": 0, "checkpoints": []}
    try:
        with (args.out / "metrics.jsonl").open("x", encoding="utf-8") as log:
            for step in range(1, args.steps + 1):
                elapsed = time.monotonic() - started
                if elapsed > args.seconds:
                    progress["status"] = "budget_stop"
                    break
                indices = indices_for(cache["rows"], step, args.seed, 6)
                tokens, token_lengths, features, feature_lengths, durations = batch(cache["rows"], indices, device)
                lr = args.lr * min(1.0, step / 200.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / args.steps)))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss, acoustic, duration_loss = model.loss(
                    tokens, token_lengths, features, feature_lengths, durations, "direct", None
                )
                if not bool(loss.isfinite()):
                    raise RuntimeError(f"non-finite loss at step {step}")
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                progress["step"] = step
                record = {
                    "step": step,
                    "seconds": elapsed,
                    "loss": float(loss.detach()),
                    "acoustic": float(acoustic.detach()),
                    "duration": float(duration_loss.detach()),
                    "gradient_norm": float(gradient_norm),
                    "lr": lr,
                    "indices": indices,
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
                if step == 1 or step % 100 == 0 or step == args.steps:
                    print(json.dumps(record), flush=True)
                if step % args.save_every == 0 or step == args.steps:
                    path = args.out / f"text-{step:05d}.pt"
                    save_checkpoint(path, model, optimizer, step, cache, cache_hash, args.seed,
                                    args.steps, init_sha, resume_sha, args)
                    progress["checkpoints"].append({"step": step, "path": str(path), "sha256": sha256_file(path)})
                    write_json(args.out / "progress.json", progress)
                    if args.smoke:
                        progress["status"] = "smoke"
                        break
        if progress["status"] == "failed":
            progress["status"] = "completed"
    except BaseException as error:
        progress["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        progress["seconds"] = time.monotonic() - started
        write_json(args.out / "exit.json", progress)
    print(json.dumps({"DONE": progress["status"], "step": progress["step"], "seconds": progress["seconds"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
