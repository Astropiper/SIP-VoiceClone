#!/usr/bin/env python3
"""Score the fixed parent and the two 4k continuation arms on the nine cases.

Metrics: Mel L1, 2-hop frame-difference cos / magnitude / R2 in per-band
standardised space, per-band delta magnitude ratio, quiet-frame energy bias.
Read-only; CPU.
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

ROOT = Path("/data/wsl/语音信息合成")
CASES = ROOT / "实验/蒸馏还原短试-001/dev.jsonl"
HUBERT = ROOT / "模型/chinese-hubert-base-fce03754"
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


def frame_rms(wave: np.ndarray) -> np.ndarray:
    values = np.asarray(wave, dtype=np.float64).reshape(-1)
    frames = np.lib.stride_tricks.sliding_window_view(values, RMS_FRAME)[::RMS_HOP]
    return np.sqrt(np.mean(np.square(frames), axis=1))


def delta_metrics(pred: np.ndarray, true: np.ndarray, mask: np.ndarray, scale: np.ndarray) -> dict[str, float]:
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
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--mel", type=Path, required=True)
    parser.add_argument("--delta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    sys.path.insert(0, str(ROOT / "程序/SIP-VoiceClone"))
    sys.path.insert(0, str(ROOT / "实验/扩量短训-001/packages"))
    from tts.__main__ import _load_mel_decoder
    from tts.data import load_clean_waveforms
    from tts.hubert import load_hubert
    from tts.mel import load_vocos

    paths = {"frozen": args.frozen, "mel_4k": args.mel, "delta_4k": args.delta}
    for label, path in paths.items():
        if not path.is_file():
            raise SystemExit(f"missing {label}: {path}")

    hub = load_hubert(HUBERT, torch.device("cpu"))
    vocoder = load_vocos()
    decoders = {}
    meta = {}
    for label, path in paths.items():
        model, encoder_id = _load_mel_decoder(path, torch.device("cpu"))
        decoders[label] = model
        meta[label] = {"path": str(path), "sha256": sha256_file(path), "encoder_id": encoder_id}

    rows = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in rows if str(row.get("segment_id")) in ("7d08714c8595d9c3", "96cd4fa082e67c89", "84a6eba07f868c9d")]
    if "7d08714c8595d9c3" not in {str(row.get("segment_id")) for row in rows}:
        raise SystemExit("frozen dev3 is missing from the candidate manifest")

    cases: list[dict[str, Any]] = []
    with torch.inference_mode():
        for row in rows:
            if str(row.get("segment_id")) != "7d08714c8595d9c3":
                continue
            audio = Path(row["audio"])
            enc_wave, mel_wave = load_clean_waveforms(audio)
            true = vocoder.feature_extractor(mel_wave.unsqueeze(0)).transpose(1, 2)[0].numpy().astype(np.float64)
            lengths = torch.tensor([enc_wave.numel()])
            features, flen = hub(enc_wave.unsqueeze(0), lengths)
            mel_lengths = torch.tensor([true.shape[0]])
            preds = {}
            for label, model in decoders.items():
                pred = model(features, flen, mel_lengths,
                             first_frame_seconds=hub.first_frame_seconds,
                             frame_step_seconds=hub.frame_step_seconds)
                preds[label] = pred.squeeze(0).numpy().astype(np.float64)
            rms = frame_rms(mel_wave.detach().cpu().numpy())
            centres = np.arange(true.shape[0]) * (MEL_HOP / MEL_RATE)
            index = np.clip(np.round(centres / (RMS_HOP / MEL_RATE)).astype(int), 0, rms.size - 1)
            active = rms[index] >= 0.1 * float(np.max(rms[index]))
            cases.append({
                "id": str(row.get("segment_id"))[:12],
                "source": row["source"],
                "duration_s": float(mel_wave.numel() / MEL_RATE),
                "true": true,
                "preds": preds,
                "active_pair": active[:-LAG] & active[LAG:],
                "rms": rms[index],
            })

    all_mel = np.concatenate([case["true"] for case in cases], axis=0)
    scale = all_mel.std(axis=0) + 1e-6
    result: dict[str, Any] = {"task": "frozen dev3 replication check: 4k frame-difference-loss arm vs 4k Mel-only arm vs frozen parent",
                              "cases_file": str(CASES), "cases_sha256": sha256_file(CASES),
                              "checkpoints": meta, "lag_frames": LAG, "cases": [], "summary": {}}
    for label in paths:
        per_case = []
        for case in cases:
            pred = case["preds"][label]
            true = case["true"]
            dp = pred[LAG:] - pred[:-LAG]
            dt = true[LAG:] - true[:-LAG]
            quiet = case["rms"] < 0.1 * float(np.max(case["rms"]))
            quiet_bias = None
            if quiet.sum() >= 2:
                quiet_bias = float(np.mean(np.logaddexp.reduce(pred[quiet], axis=1)
                                           - np.logaddexp.reduce(true[quiet], axis=1)))
            per_case.append({
                "case": case["id"],
                "duration_s": case["duration_s"],
                "mel_l1": float(np.abs(pred - true).mean()),
                "mel_l1_active": float(np.abs(pred[:-LAG][case["active_pair"]] - true[:-LAG][case["active_pair"]]).mean())
                if case["active_pair"].sum() else None,
                "quiet_log_energy_bias": quiet_bias,
                "band_delta_mag_ratio_high": float(np.median(
                    np.abs(dp).mean(axis=0)[66:] / (np.abs(dt).mean(axis=0)[66:] + 1e-9))),
                "band_delta_mag_ratio_mid": float(np.median(
                    np.abs(dp).mean(axis=0)[33:66] / (np.abs(dt).mean(axis=0)[33:66] + 1e-9))),
                "band_delta_mag_ratio_low": float(np.median(
                    np.abs(dp).mean(axis=0)[:33] / (np.abs(dt).mean(axis=0)[:33] + 1e-9))),
                **delta_metrics(dp, dt, case["active_pair"], scale),
            })
        def agg(key: str) -> float | None:
            values = [c[key] for c in per_case if c.get(key) is not None and np.isfinite(c[key])]
            return float(np.mean(values)) if values else None
        result["summary"][label] = {
            "mel_l1_mean": agg("mel_l1"),
            "mel_l1_active_mean": agg("mel_l1_active"),
            "cos_mean": agg("cos_mean"),
            "mag_ratio_mean": agg("mag_ratio"),
            "r2_centred_mean": agg("r2_centred"),
            "high_delta_mag_ratio_mean": agg("band_delta_mag_ratio_high"),
            "mid_delta_mag_ratio_mean": agg("band_delta_mag_ratio_mid"),
            "low_delta_mag_ratio_mean": agg("band_delta_mag_ratio_low"),
            "quiet_log_energy_bias_mean": agg("quiet_log_energy_bias"),
        }
        result["cases"].append({"label": label, "per_case": per_case})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
