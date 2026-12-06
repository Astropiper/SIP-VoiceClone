#!/usr/bin/env python3
"""One-purpose Mel training entry: fresh cosine cycle and/or two selection sets.

Mirrors ``tts train-mel`` (same step, schedule, batch order) but supports
resuming weights with a new LR cycle and tracking more than one validation
manifest.  Experiment-local; does not modify the shared trainer.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import BatchSampler, DataLoader

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/wsl/语音信息合成")
HUBERT = ROOT / "模型/chinese-hubert-base-fce03754"
MODEL_CONFIG = ROOT / "程序/SIP-VoiceClone/configs/model_config.json"


def schedule(update: int, total: int) -> float:
    warmup = max(1, int(total * 0.05))
    if update < warmup:
        return (update + 1) / warmup
    if update >= total:
        return 0.0
    progress = (update - warmup) / (total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--valid-manifest", type=Path, required=True,
                        help="primary selection manifest")
    parser.add_argument("--extra-valid", type=Path,
                        help="optional second selection manifest (A/B arm)")
    parser.add_argument("--start-checkpoint", type=Path,
                        help="resume weights/optimizer and start a new LR cycle")
    parser.add_argument("--best-init", type=float,
                        help="initial primary best loss (defaults to checkpoint best_loss)")
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    from tts.data import CleanDataset, collate_clean, read_manifest, validate_disjoint_sources
    from tts.hubert import load_hubert
    from tts.mel import MelDecoder, MelDecoderConfig, extract_mel_targets, make_mel_extractor, mel_valid_mask
    from tts.train import load_checkpoint

    device = torch.device(args.device)
    training = read_manifest(args.train_manifest)
    select = read_manifest(args.valid_manifest)
    extra = read_manifest(args.extra_valid) if args.extra_valid else None
    validate_disjoint_sources(training, select, *([extra] if extra else []))

    torch.manual_seed(args.seed)
    encoder = load_hubert(HUBERT, device)
    options = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))["train-mel"]
    config = MelDecoderConfig(acoustic_dim=encoder.dim, **options)
    model = MelDecoder(config).to(device)
    extractor = make_mel_extractor()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda update: schedule(update, args.updates))

    start_update = 0
    epoch = 0
    best_primary = args.best_init if args.best_init is not None else math.inf
    if args.start_checkpoint is not None:
        checkpoint = load_checkpoint(args.start_checkpoint, "train-mel")
        if checkpoint["encoder_sha256"] != encoder.content_id:
            raise ValueError("Checkpoint was trained with a different encoder")
        if checkpoint["model_config"] != asdict(config):
            raise ValueError("Checkpoint model config differs from the current config")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict({
            "state": checkpoint["optimizer"]["state"],
            "param_groups": optimizer.param_groups,
        })
        start_update = checkpoint["update"]
        epoch = checkpoint["epoch"]
        if args.best_init is None:
            best_primary = checkpoint["best_loss"]
        if checkpoint["rng"]["device"] == device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["rng"]["accelerator"], device)
        torch.set_rng_state(checkpoint["rng"]["cpu"])
        checkpoint.clear()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir
    (output / "model_config.json").write_text(
        json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
    (output / "training_config.json").write_text(json.dumps({
        **{key: str(value) if isinstance(value, Path) else value
           for key, value in vars(args).items()},
        "device": str(device),
        "start_update": start_update,
        "best_init": best_primary,
        "manifest_sha256": [
            __import__("hashlib").sha256(path.read_bytes()).hexdigest()
            for path in (args.train_manifest, args.valid_manifest)
        ] + ([__import__("hashlib").sha256(args.extra_valid.read_bytes()).hexdigest()]
             if args.extra_valid else []),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    metrics_path = output / "metrics.jsonl"
    log_path = output / "train.log"

    def emit(record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    with log_path.open("a", encoding="utf-8") as log:
        print(f"\n[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] Started train-cycle",
              file=log)
        print(json.dumps({key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()}, ensure_ascii=False), file=log)

    def mel_loss(batch) -> tuple[torch.Tensor, int]:
        features, lengths = encoder(batch["waveforms"].to(device), batch["lengths"])
        targets, mel_lengths = extract_mel_targets(
            extractor, batch["mel_waveforms"], batch["mel_waveform_lengths"])
        targets, mel_lengths = targets.to(device), mel_lengths.to(device)
        prediction = model(
            features, lengths, mel_lengths, targets.shape[1],
            first_frame_seconds=encoder.first_frame_seconds,
            frame_step_seconds=encoder.frame_step_seconds,
        )
        valid = mel_valid_mask(mel_lengths, targets.shape[1])
        error = F.l1_loss(prediction, targets, reduction="none").mean(dim=-1)
        return error.masked_fill(~valid, 0).sum() / valid.sum(), int(mel_lengths.sum())

    @torch.no_grad()
    def evaluate(clips) -> float:
        model.eval()
        loader = DataLoader(CleanDataset(clips), collate_fn=collate_clean,
                            batch_size=args.batch_size, num_workers=args.workers)
        frames = 0
        total = 0.0
        for batch in loader:
            loss, count = mel_loss(batch)
            total += float(loss) * count
            frames += count
        model.train()
        return total / frames

    def payload() -> dict:
        return {
            "version": 1, "stage": "train-mel",
            "model_config": asdict(config), "encoder_sha256": encoder.content_id,
            "settings": {
                "updates": args.updates, "batch_size": args.batch_size,
                "accumulate": 1, "lr": args.lr, "weight_decay": args.weight_decay,
                "seed": args.seed,
                "manifest_sha256": [
                    __import__("hashlib").sha256(path.read_bytes()).hexdigest()
                    for path in (args.train_manifest, args.valid_manifest)
                ] + ([__import__("hashlib").sha256(args.extra_valid.read_bytes()).hexdigest()]
                     if args.extra_valid else []),
            },
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": {"cpu": torch.get_rng_state(), "device": device.type,
                    **({"accelerator": torch.cuda.get_rng_state(device)}
                       if device.type == "cuda" else {})},
            "best_loss": best_primary, "update": start_update + update,
            "epoch": epoch, "next_batch": 0,
        }

    def save(name: str) -> None:
        torch.save(payload(), output / name)

    model.train()
    update = 0
    cycle_best = math.inf
    extra_best = math.inf
    running_sum = 0.0
    running_frames = 0
    while update < args.updates:
        order = torch.randperm(
            len(training), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        batches = list(BatchSampler(order, args.batch_size, drop_last=False))
        loader = DataLoader(CleanDataset(training), collate_fn=collate_clean,
                            batch_sampler=batches, num_workers=args.workers)
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, frames = mel_loss(batch)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite training loss before update {update + 1}")
            (loss * frames).backward()
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.grad.div_(frames)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            update += 1
            running_sum += float(loss) * frames
            running_frames += frames
            if update % args.log_every == 0 or update == args.updates:
                emit({"split": "train", "update": start_update + update,
                      "loss": running_sum / running_frames, "lr": lr})
                running_sum = 0.0
                running_frames = 0
            if update % args.eval_every == 0 or update == args.updates:
                primary = evaluate(select)
                extra_loss = evaluate(extra) if extra else None
                improved = primary < best_primary
                if improved:
                    best_primary = primary
                    save("best.pt")
                if primary < cycle_best:
                    cycle_best = primary
                    save("best-cycle.pt")
                if extra is not None and extra_loss < extra_best:
                    extra_best = extra_loss
                    save("best-old2.pt")
                save("last.pt")
                record = {"split": "validation", "update": start_update + update,
                          "loss": primary, "best_checkpoint": improved,
                          "cycle_best": cycle_best}
                if extra_loss is not None:
                    record["extra_loss"] = extra_loss
                    record["extra_best"] = extra_best
                emit(record)
            if update >= args.updates:
                break
        epoch += 1

    with log_path.open("a", encoding="utf-8") as log:
        print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] Finished train-cycle",
              file=log)
        print(json.dumps({"updates": start_update + update, "best_primary": best_primary,
                          "cycle_best": cycle_best,
                          "extra_best": extra_best if extra else None}), file=log)
    print(json.dumps({"best_primary": best_primary, "cycle_best": cycle_best,
                      "extra_best": extra_best if extra else None}), flush=True)


if __name__ == "__main__":
    main()
