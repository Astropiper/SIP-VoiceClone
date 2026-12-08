"""Causal feature-detail test for the direct HuBERT path.

The decoder is fixed.  We only change its input features along time:
  orig      fixed HuBERT features
  smooth3   moving average over 3 Mel frames (~32 ms)
  smooth5   moving average over 5 Mel frames (~53 ms)
  shift2    features rolled by +2 Mel frames (~21 ms)
  detail    orig - smooth5 (high-pass residual only)

If the decoder uses fine temporal detail, smoothing or shifting the input
should reduce the frame-difference match with the true Mel.  If the output is
nearly unchanged, the decoder is not using that detail.  Read-only, CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import numpy as np
import torch

ROOT_DEFAULT = Path("/data/wsl/语音信息合成")
CASES_REL = Path("实验/整句续练对照-001/cases.jsonl")
HUBERT_REL = Path("模型/chinese-hubert-base-fce03754")
DECODERS = {
    "wide_256_l12": Path("实验/层与还原对照-001/runs/wide/last.pt"),
    "middle_256_l6": Path("实验/层与还原对照-001/runs/middle/last.pt"),
}
LAG = 2
MEL_HOP = 256
MEL_RATE = 24_000
RMS_FRAME = 480
RMS_HOP = 240


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    pad = window // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(values.shape[1])], axis=1)


def frame_rms(wave: np.ndarray) -> np.ndarray:
    values = np.asarray(wave, dtype=np.float64).reshape(-1)
    frames = np.lib.stride_tricks.sliding_window_view(values, RMS_FRAME)[::RMS_HOP]
    return np.sqrt(np.mean(np.square(frames), axis=1))


def metrics(pred: np.ndarray, true: np.ndarray, mask: np.ndarray, scale: np.ndarray) -> dict[str, float]:
    if mask.sum() < 4:
        return {"n": int(mask.sum())}
    p = pred[mask] / scale
    t = true[mask] / scale
    pn = np.linalg.norm(p, axis=1)
    tn = np.linalg.norm(t, axis=1)
    keep = tn > max(1e-8, float(np.percentile(tn, 10)))
    p, t, pn, tn = p[keep], t[keep], pn[keep], tn[keep]
    if p.shape[0] < 4:
        return {"n": int(p.shape[0])}
    cos = np.sum(p * t, axis=1) / (pn * tn + 1e-12)
    centred = t - t.mean(axis=0, keepdims=True)
    sst = float(np.sum(centred**2))
    return {
        "n": int(p.shape[0]),
        "cos_mean": float(cos.mean()),
        "cos_median": float(np.median(cos)),
        "mag_ratio": float(pn.mean() / (tn.mean() + 1e-12)),
        "pearson": float(np.corrcoef(p.ravel(), t.ravel())[0, 1]),
        "r2_centred": float(1.0 - np.sum((p - t) ** 2) / sst) if sst > 0 else float("nan"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    root = args.root
    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    sys.path.insert(0, str(root / "程序/SIP-VoiceClone"))
    sys.path.insert(0, str(root / "实验/层与还原对照-001"))
    sys.path.insert(0, str(root / "实验/扩量短训-001/packages"))

    from features import LayerEncoder
    from tts.__main__ import _load_mel_decoder
    from tts.data import load_clean_waveforms
    from tts.hubert import load_hubert
    from tts.mel import align_features, load_vocos

    cases_path = root / CASES_REL
    rows = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any("封存" in json.dumps(row, ensure_ascii=False) for row in rows):
        raise SystemExit("sealed marker found in cases; refusing to run")

    base = load_hubert(root / HUBERT_REL, torch.device("cpu"))
    vocoder = load_vocos()
    layer12 = LayerEncoder(base, 12)
    layer6 = LayerEncoder(base, 6)
    decoders = {}
    for name, rel in DECODERS.items():
        model, _ = _load_mel_decoder(root / rel, torch.device("cpu"))
        decoders[name] = model

    cases: list[dict[str, Any]] = []
    with torch.inference_mode():
        for row in rows:
            audio = Path(row["audio"])
            if sha256_file(audio) != row["sha256"]:
                raise SystemExit(f"audio digest changed: {audio}")
            enc_wave, mel_wave = load_clean_waveforms(audio)
            mel = vocoder.feature_extractor(mel_wave.unsqueeze(0)).transpose(1, 2)[0].numpy().astype(np.float64)
            wave_lengths = torch.tensor([enc_wave.numel()])
            f12, flen = layer12(enc_wave.unsqueeze(0), wave_lengths)
            f6, _ = layer6(enc_wave.unsqueeze(0), wave_lengths)
            feats = {
                "layer12": f12.squeeze(0).numpy().astype(np.float64),
                "layer6": f6.squeeze(0).numpy().astype(np.float64),
            }
            rms = frame_rms(mel_wave.detach().cpu().numpy())
            centres = np.arange(mel.shape[0]) * (MEL_HOP / MEL_RATE)
            index = np.clip(np.round(centres / (RMS_HOP / MEL_RATE)).astype(int), 0, rms.size - 1)
            active = rms[index] >= 0.1 * float(np.max(rms[index]))
            cases.append({
                "id": row.get("id") or row["pcm_sha256"][:12],
                "source": row["source"],
                "mel": mel,
                "features": feats,
                "flen": int(flen.item()),
                "active_pair": active[:-LAG] & active[LAG:],
            })

    all_mel = np.concatenate([c["mel"] for c in cases], axis=0)
    scale = all_mel.std(axis=0) + 1e-6

    variants = {
        "orig": lambda f: f,
        "smooth3": lambda f: moving_average(f, 3),
        "smooth5": lambda f: moving_average(f, 5),
        "shift2": lambda f: np.roll(f, 2, axis=0),
        "detail": lambda f: f - moving_average(f, 5),
        "gain0.5": lambda f: f + 0.5 * (f - moving_average(f, 5)),
        "gain1": lambda f: f + 1.0 * (f - moving_average(f, 5)),
        "gain2": lambda f: f + 2.0 * (f - moving_average(f, 5)),
        "gain4": lambda f: f + 4.0 * (f - moving_average(f, 5)),
    }

    result: dict[str, Any] = {"cases": [], "decoders": {}, "feature_detail": {}}
    with torch.inference_mode():
        for name, model in decoders.items():
            per_variant: dict[str, list[dict[str, Any]]] = {v: [] for v in variants}
            feature_ratio: dict[str, list[float]] = {v: [] for v in variants}
            for case in cases:
                source_key = "layer6" if name == "middle_256_l6" else "layer12"
                original = case["features"][source_key]
                # Feature frame-difference magnitude relative to the original features.
                src_delta = original[LAG:] - original[:-LAG]
                src_norm = np.linalg.norm(src_delta, axis=1).mean()
                lengths = torch.tensor([case["flen"]])
                mel_lengths = torch.tensor([case["mel"].shape[0]])
                for variant, fn in variants.items():
                    changed = fn(original)
                    f = torch.tensor(changed, dtype=torch.float32).unsqueeze(0)
                    pred = model(f, lengths, mel_lengths,
                                 first_frame_seconds=base.first_frame_seconds,
                                 frame_step_seconds=base.frame_step_seconds)
                    pred_np = pred.squeeze(0).numpy().astype(np.float64)
                    dp = pred_np[LAG:] - pred_np[:-LAG]
                    dt = case["mel"][LAG:] - case["mel"][:-LAG]
                    per_variant[variant].append({"case": case["id"], **metrics(dp, dt, case["active_pair"], scale)})
                    changed_delta = changed[LAG:] - changed[:-LAG]
                    feature_ratio[variant].append(
                        float(np.linalg.norm(changed_delta, axis=1).mean() / (src_norm + 1e-12))
                    )
            result["decoders"][name] = {
                variant: {
                    "cases": per_variant[variant],
                    "feature_delta_ratio_mean": float(np.mean(feature_ratio[variant])),
                    "cos_mean_mean": float(np.mean([m.get("cos_mean", np.nan) for m in per_variant[variant]])),
                    "mag_ratio_mean": float(np.mean([m.get("mag_ratio", np.nan) for m in per_variant[variant]])),
                    "r2_centred_mean": float(np.mean([m.get("r2_centred", np.nan) for m in per_variant[variant]])),
                } for variant in variants
            }
            result["cases"].append({"decoder": name, "n": len(cases)})

    result["protocol"] = {
        "cases_file": str(cases_path),
        "cases_sha256": sha256_file(cases_path),
        "hubert": str(root / HUBERT_REL),
        "decoders": {k: {"path": str(root / v), "sha256": sha256_file(root / v)} for k, v in DECODERS.items()},
        "lag_frames": LAG,
        "variants": {"smooth3": 3, "smooth5": 5, "shift2": 2},
        "note": "Fixed decoders; only the input feature sequence is changed. No training, no GPU.",
    }
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "summary": {
            name: {v: {k: round(d[v][k], 4) for k in ("feature_delta_ratio_mean", "cos_mean_mean", "mag_ratio_mean", "r2_centred_mean")}
                   for v in variants}
            for name, d in result["decoders"].items()
        },
    }, ensure_ascii=False, indent=1))
    layer12.close()
    layer6.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
