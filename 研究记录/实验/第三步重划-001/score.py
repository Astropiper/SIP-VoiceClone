#!/usr/bin/env python3
"""Score one Mel decoder over whole manifests without writing audio.

Uses the same target extraction and valid-frame mask as ``tts train-mel``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/wsl/语音信息合成")
HUBERT = ROOT / "模型/chinese-hubert-base-fce03754"
BINS = ((0.0, 3.0, "under_3s"), (3.0, 5.0, "between_3_5s"),
        (5.0, 8.0, "between_5_8s"), (8.0, 12.0, "between_8_12s"),
        (12.0, float("inf"), "over_12s"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--item", action="append", required=True,
                        help="label=manifest path; repeatable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    from tts.data import load_clean_waveforms, read_manifest
    from tts.hubert import load_hubert
    from tts.mel import MelDecoder, MelDecoderConfig, load_vocos
    from tts.train import load_checkpoint

    device = torch.device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, "train-mel")
    decoder = MelDecoder(MelDecoderConfig(**checkpoint["model_config"])).to(device).eval()
    decoder.load_state_dict(checkpoint["model"])
    encoder = load_hubert(HUBERT, device)
    if checkpoint["encoder_sha256"] != encoder.content_id:
        raise ValueError("Mel checkpoint was trained with a different encoder")
    mel_extractor = load_vocos().feature_extractor

    args.output.mkdir(parents=True, exist_ok=False)
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_update": checkpoint["update"],
        "checkpoint_best_loss": checkpoint["best_loss"],
        "items": {},
    }
    all_rows = []
    for item in args.item:
        label, path = item.split("=", 1)
        clips = read_manifest(path)
        rows = []
        for clip in clips:
            encoder_waveform, mel_waveform = load_clean_waveforms(clip.path)
            with torch.no_grad():
                features, valid = encoder(
                    encoder_waveform.unsqueeze(0).to(device),
                    torch.tensor([encoder_waveform.numel()]),
                )
                reference = mel_extractor(mel_waveform.unsqueeze(0)).transpose(1, 2)
                mel_lengths = torch.tensor([reference.size(1)], device=device)
                prediction = decoder(features, valid, mel_lengths)
                mel_l1 = float(F.l1_loss(prediction, reference.to(device)).item())
            duration = encoder_waveform.numel() / 16_000
            rows.append({
                "split": label, "source": clip.source,
                "path": str(clip.path), "duration_s": round(duration, 3),
                "mel_frames": int(reference.size(1)), "mel_l1": round(mel_l1, 6),
            })
        all_rows.extend(rows)

        frames = sum(row["mel_frames"] for row in rows)
        weighted = sum(row["mel_l1"] * row["mel_frames"] for row in rows) / frames
        values = sorted(row["mel_l1"] for row in rows)
        bins = {}
        for low, high, name in BINS:
            group = [row for row in rows if low <= row["duration_s"] < high]
            if not group:
                continue
            group_frames = sum(row["mel_frames"] for row in group)
            bins[name] = {
                "clips": len(group),
                "frame_weighted_mel_l1": round(
                    sum(row["mel_l1"] * row["mel_frames"] for row in group) / group_frames, 6),
                "clip_mean_mel_l1": round(sum(row["mel_l1"] for row in group) / len(group), 6),
                "clip_median_mel_l1": sorted(row["mel_l1"] for row in group)[len(group) // 2],
            }
        summary["items"][label] = {
            "manifest": str(path),
            "clips": len(rows),
            "seconds": round(sum(row["duration_s"] for row in rows), 3),
            "mel_frames": frames,
            "frame_weighted_mel_l1": round(weighted, 6),
            "clip_mean_mel_l1": round(sum(values) / len(values), 6),
            "clip_median_mel_l1": values[len(values) // 2],
            "clip_p90_mel_l1": values[int(0.9 * (len(values) - 1))],
            "bins": bins,
        }
        print(json.dumps({"label": label, **summary["items"][label]}, ensure_ascii=False), flush=True)

    with (args.output / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        for row in all_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
