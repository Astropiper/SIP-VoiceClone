#!/usr/bin/env python3
"""Render train/valid/test samples through one trained Mel decoder."""
from __future__ import annotations

import argparse
import html
import json
import random
from pathlib import Path

import soundfile
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/wsl/语音信息合成")
HUBERT = ROOT / "模型/chinese-hubert-base-fce03754"
SPLIT = HERE / "split"
BINS = ((0.0, 3.0, "under_3s"), (3.0, 5.0, "between_3_5s"),
        (5.0, 8.0, "between_5_8s"), (8.0, 12.0, "between_8_12s"),
        (12.0, float("inf"), "over_12s"))


def select(rows: list[dict], count: int, seed: int) -> list[dict]:
    if count >= len(rows):
        return list(rows)
    return random.Random(seed).sample(rows, count)


def bins_of(rows: list[dict]) -> dict:
    result = {}
    for low, high, name in BINS:
        group = [row for row in rows if low <= row["duration_s"] < high]
        if not group:
            continue
        frames = sum(row["mel_frames"] for row in group)
        result[name] = {
            "clips": len(group),
            "frame_weighted_mel_l1": round(
                sum(row["mel_l1"] * row["mel_frames"] for row in group) / frames, 6),
            "clip_median_mel_l1": sorted(row["mel_l1"] for row in group)[len(group) // 2],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=("full", "1h", "0.5h"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--splits", default="train,valid,test")
    parser.add_argument("--train-count", type=int, default=8)
    parser.add_argument("--valid-count", type=int, default=12)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--reference", choices=("all", "auto", "none"), default="all")
    parser.add_argument("--label")
    args = parser.parse_args()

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

    label = args.label or args.run
    output = args.output or HERE / "render" / label
    output.mkdir(parents=True, exist_ok=False)

    wanted = [name.strip() for name in args.splits.split(",") if name.strip()]
    selections = {}
    for split in wanted:
        if split == "train":
            selections[split] = select(read_manifest(SPLIT / f"{args.run}-train.jsonl"),
                                       args.train_count, 20261206)
        elif split == "valid":
            selections[split] = select(read_manifest(SPLIT / f"{args.run}-valid.jsonl"),
                                       args.valid_count, 20261206)
        elif split == "test":
            rows = read_manifest(SPLIT / f"{args.run}-test.jsonl")
            selections[split] = rows[:args.test_limit] if args.test_limit else rows
        else:
            raise ValueError(f"unknown split {split}")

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
                kwargs = {}
                if hasattr(encoder, "first_frame_seconds"):
                    kwargs["first_frame_seconds"] = encoder.first_frame_seconds
                if hasattr(encoder, "frame_step_seconds"):
                    kwargs["frame_step_seconds"] = encoder.frame_step_seconds
                try:
                    prediction = decoder(features, valid, mel_lengths, **kwargs)
                except TypeError:
                    prediction = decoder(features, valid, mel_lengths)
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
                "mel_frames": int(reference.size(1)),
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

    summary = {}
    for split in wanted:
        rows = [row for row in metrics if row["split"] == split]
        values = sorted(row["mel_l1"] for row in rows)
        frames = sum(row["mel_frames"] for row in rows)
        buckets = {}
        for low, high in ((1.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 12.0)):
            group = sorted(row["mel_l1"] for row in rows if low <= row["duration_s"] < high)
            buckets[f"{low:g}-{high:g}s"] = {
                "clips": len(group),
                "median_mel_l1": group[len(group) // 2] if group else None,
                "mean_mel_l1": sum(group) / len(group) if group else None,
                "worst": group[-1] if group else None,
            }
        summary[split] = {
            "clips": len(values),
            "frame_weighted_mel_l1": round(
                sum(row["mel_l1"] * row["mel_frames"] for row in rows) / frames, 6),
            "median_mel_l1": values[len(values) // 2] if values else None,
            "mean_mel_l1": sum(values) / len(values) if values else None,
            "worst": values[-1] if values else None,
            "bins": bins_of(rows),
            "buckets": buckets,
        }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    rows = []
    for split in wanted:
        group = [row for row in metrics if row["split"] == split]
        rows.append(f"<h2>{split}（{len(group)} 条）</h2>")
        rows.append("<table><thead><tr><th>#</th><th>文本</th><th>时长/s</th><th>Mel L1</th>"
                    "<th>原音 16 kHz</th><th>真实频谱重发声 24 kHz</th><th>模型重发声 24 kHz</th></tr></thead><tbody>")
        for row in group:
            reference_cell = "<td>（未渲染）</td>"
            if row["rms_reference"] is not None:
                reference_cell = (
                    f'<td><audio controls preload="none" '
                    f'src="{split}/{row["id"]}-reference.wav"></audio></td>'
                )
            rows.append(
                "<tr>"
                f"<td>{html.escape(row['id'])}</td>"
                f"<td>{html.escape(row['text'] or '')}</td>"
                f"<td>{row['duration_s']}</td>"
                f"<td>{row['mel_l1']}</td>"
                f'<td><audio controls preload="none" src="{split}/{row["id"]}-original.wav"></audio></td>'
                f"{reference_cell}"
                f'<td><audio controls preload="none" src="{split}/{row["id"]}-prediction.wav"></audio></td>'
                "</tr>"
            )
        rows.append("</tbody></table>")
    page = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>第三步重划 {html.escape(label)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccc;padding:.35rem;vertical-align:top}}audio{{width:220px}}h2{{margin-top:2rem}}code{{background:#eee}}</style>
<h1>第三步重划：{html.escape(label)}</h1>
<p>训练随机 {len([r for r in metrics if r['split']=='train'])} 条、验证 {len([r for r in metrics if r['split']=='valid'])} 条、测试 {len([r for r in metrics if r['split']=='test'])} 条。原音 16 kHz；真实频谱与预测均为同一 Vocos 24 kHz。Mel L1 为有效帧平均绝对误差。</p>
<p>按 1–3 / 3–5 / 5–8 / 8–12 秒分段见 <code>summary.json</code>。</p>
<p>汇总：<code>{html.escape(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ('bins', 'buckets')} for k, v in summary.items()}, ensure_ascii=False))}</code></p>
{''.join(rows)}
</html>"""
    (output / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
