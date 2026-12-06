#!/usr/bin/env python3
"""Render train/valid/test samples through one trained Mel decoder."""
from __future__ import annotations

import argparse
import html
import json
import math
import random
from pathlib import Path

import soundfile
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/wsl/语音信息合成")
HUBERT = ROOT / "模型/chinese-hubert-base-fce03754"
SPLIT = HERE / "split"


def select(rows: list[dict], count: int, seed: int) -> list[dict]:
    if count >= len(rows):
        return list(rows)
    return random.Random(seed).sample(rows, count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=("full", "1h", "0.5h"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--splits", default="train,valid,test")
    parser.add_argument("--reference", choices=("auto", "all", "none"), default="auto")
    parser.add_argument("--label")
    args = parser.parse_args()
    splits = [name.strip() for name in args.splits.split(",") if name.strip()]
    if not splits or set(splits) - {"train", "valid", "test"}:
        parser.error("--splits must be a nonempty subset of train,valid,test")
    label = args.label or args.run

    from tts.data import load_clean_waveforms, read_manifest
    from tts.hubert import load_hubert
    from tts.mel import MelDecoder, MelDecoderConfig, load_vocos
    from tts.train import load_checkpoint

    device = torch.device(args.device)
    checkpoint_path = args.checkpoint or HERE / "runs" / args.run / "model" / "best.pt"
    checkpoint = load_checkpoint(checkpoint_path, "train-mel")
    decoder = MelDecoder(MelDecoderConfig(**checkpoint["model_config"])).to(device).eval()
    decoder.load_state_dict(checkpoint["model"])
    encoder = load_hubert(HUBERT, device)
    if checkpoint["encoder_sha256"] != encoder.content_id:
        raise ValueError("Mel checkpoint was trained with a different encoder")
    vocoder = load_vocos()

    output = args.output or HERE / "render" / label
    output.mkdir(parents=True, exist_ok=False)

    selections = {}
    for split in splits:
        if split == "test":
            selections[split] = read_manifest(SPLIT / f"{args.run}-test.jsonl")
        else:
            selections[split] = select(read_manifest(SPLIT / f"{args.run}-{split}.jsonl"), 8 if split == "train" else 12, 20261206)
    if args.test_limit:
        selections["test"] = selections["test"][:args.test_limit]

    metrics: list[dict] = []
    for split, clips in selections.items():
        directory = output / split
        directory.mkdir()
        for index, clip in enumerate(clips, 1):
            encoder_waveform, mel_waveform = load_clean_waveforms(clip.path)
            with torch.no_grad():
                features, valid = encoder(
                    encoder_waveform.unsqueeze(0).to(device),
                    torch.tensor([encoder_waveform.numel()]),
                )
                reference = vocoder.feature_extractor(mel_waveform.unsqueeze(0)).transpose(1, 2)
                mel_lengths = torch.tensor([reference.size(1)], device=device)
                prediction = decoder(
                    features, valid, mel_lengths,
                    first_frame_seconds=encoder.first_frame_seconds,
                    frame_step_seconds=encoder.frame_step_seconds,
                )
                reference_device = reference.to(device)
                mel_l1 = float(F.l1_loss(prediction, reference_device).item())

            stem = f"{index:04d}-{clip.path.stem}"
            predicted_wave = vocoder.decode(prediction.transpose(1, 2).contiguous().cpu()).squeeze(0).clamp(-1, 1)
            soundfile.write(directory / f"{stem}-prediction.wav", predicted_wave.numpy(), 24_000)
            soundfile.write(directory / f"{stem}-original.wav", encoder_waveform.numpy(), 16_000)
            reference_wave = None
            if args.reference == "all" or (args.reference == "auto" and split in ("train", "valid")):
                reference_wave = vocoder.decode(reference.transpose(1, 2).contiguous().cpu()).squeeze(0).clamp(-1, 1)
                soundfile.write(directory / f"{stem}-reference.wav", reference_wave.numpy(), 24_000)

            metrics.append({
                "run": label, "split": split, "id": stem,
                "source": clip.source, "duration_s": round(encoder_waveform.numel() / 16_000, 3),
                "mel_l1": round(mel_l1, 6),
                "rms_prediction": round(float(predicted_wave.pow(2).mean().sqrt()), 6),
                "peak_prediction": round(float(predicted_wave.abs().max()), 6),
                "rms_reference": None if reference_wave is None else round(float(reference_wave.pow(2).mean().sqrt()), 6),
                "peak_reference": None if reference_wave is None else round(float(reference_wave.abs().max()), 6),
                "text": clip.text,
            })
            print(json.dumps(metrics[-1], ensure_ascii=False), flush=True)

    with (output / "metrics.jsonl").open("x", encoding="utf-8") as stream:
        for row in metrics:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def stats(values: list[float]) -> dict:
        ordered = sorted(values)
        return {
            "clips": len(ordered),
            "median_mel_l1": ordered[len(ordered) // 2] if ordered else None,
            "mean_mel_l1": sum(ordered) / len(ordered) if ordered else None,
            "worst": ordered[-1] if ordered else None,
        }

    buckets = ((1.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 12.0))
    summary = {}
    for split in splits:
        group = [row for row in metrics if row["split"] == split]
        entry = stats([row["mel_l1"] for row in group])
        entry["buckets"] = {
            f"{low:g}-{high:g}s": stats([
                row["mel_l1"] for row in group
                if low <= row["duration_s"] < high
            ])
            for low, high in buckets
        }
        summary[split] = entry
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    rows = []
    for split in splits:
        group = [row for row in metrics if row["split"] == split]
        rows.append(f"<h2>{split}（{len(group)} 条）</h2>")
        rows.append("<table><thead><tr><th>#</th><th>文本</th><th>时长/s</th><th>Mel L1</th><th>原音</th><th>真实频谱重发声</th><th>模型重发声</th></tr></thead><tbody>")
        for row in group:
            reference = ""
            if row["rms_reference"] is not None:
                reference = f'<audio controls preload="none" src="{row["split"]}/{row["id"]}-reference.wav"></audio>'
            rows.append(
                "<tr>"
                f"<td>{html.escape(row['id'])}</td>"
                f"<td>{html.escape(row['text'] or '')}</td>"
                f"<td>{row['duration_s']}</td>"
                f"<td>{row['mel_l1']}</td>"
                f'<td><audio controls preload="none" src="{row["split"]}/{row["id"]}-original.wav"></audio></td>'
                f"<td>{reference}</td>"
                f'<td><audio controls preload="none" src="{row["split"]}/{row["id"]}-prediction.wav"></audio></td>'
                "</tr>"
            )
        rows.append("</tbody></table>")
    page = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>第三步重划 {html.escape(label)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccc;padding:.35rem;vertical-align:top}}audio{{width:220px}}h2{{margin-top:2rem}}code{{background:#eee}}</style>
<h1>第三步重划：{html.escape(label)}</h1>
<p>渲染分段：{html.escape(', '.join(splits))}。原音 16 kHz；真实频谱与预测均为同一 Vocos 24 kHz。Mel L1 为有效帧平均绝对误差。</p>
<p>汇总：<code>{html.escape(json.dumps(summary, ensure_ascii=False))}</code></p>
{''.join(rows)}
</html>"""
    (output / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
