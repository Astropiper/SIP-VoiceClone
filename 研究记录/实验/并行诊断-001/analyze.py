"""Read-only HuBERT direct-path diagnostics.

A. Can the fixed HuBERT features linearly read the short-time Mel change that
   the decoder is missing?  Leave-one-case-out and leave-one-session-out ridge
   probes, with a time-shifted-feature control and a smoothed-Mel reference.
E1. How far is each decoder's predicted Mel from the true Vocos Mel
   distribution (band bias, band spread, frame-difference magnitude, tail
   fraction, quiet-frame energy)?

No training, no GPU, no sealed cases.  All inputs are the nine frozen
development cases from 实验/整句续练对照-001/cases.jsonl.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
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
    "control_128_l12": Path("实验/层与还原对照-001/runs/control/last.pt"),
    "wide_256_l12": Path("实验/层与还原对照-001/runs/wide/last.pt"),
    "middle_256_l6": Path("实验/层与还原对照-001/runs/middle/last.pt"),
}

LAG = 2                 # 2 * 10.667 ms = 21.33 ms, same lag as the band report
ALPHA = 10.0
ALPHAS = (1.0, 10.0, 100.0)
SHIFT_FRAMES = 16       # 16 * 10.667 ms = 170.7 ms, same offset as the timing arm
SMOOTH_WINDOW = 5       # 53.3 ms moving average
MEL_HOP = 256
MEL_RATE = 24_000
RMS_FRAME = 480         # 20 ms
RMS_HOP = 240           # 10 ms


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def frame_rms(wave: np.ndarray) -> np.ndarray:
    values = np.asarray(wave, dtype=np.float64).reshape(-1)
    if values.size < RMS_FRAME:
        return np.zeros(0, dtype=np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(values, RMS_FRAME)[::RMS_HOP]
    return np.sqrt(np.mean(np.square(frames), axis=1))


def mel_rms_frames(wave: torch.Tensor, mel_frames: int) -> np.ndarray:
    """RMS at the 10 ms grid, then nearest-neighbour onto Mel frame centres."""
    rms = frame_rms(wave.detach().cpu().numpy())
    if rms.size == 0:
        return np.zeros(mel_frames, dtype=np.float64)
    centres = np.arange(mel_frames) * (MEL_HOP / MEL_RATE)
    index = np.clip(np.round(centres / (RMS_HOP / MEL_RATE)).astype(int), 0, rms.size - 1)
    return rms[index]


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    pad = window // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.stack(
        [np.convolve(padded[:, band], kernel, mode="valid") for band in range(values.shape[1])],
        axis=1,
    )


def delta_metrics(pred: np.ndarray, true: np.ndarray, mask: np.ndarray, scale: np.ndarray) -> dict[str, float]:
    """Metrics on frame differences in per-band-standardised space."""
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
    r2 = float(1.0 - np.sum((p - t) ** 2) / sst) if sst > 0 else float("nan")
    pearson = float(np.corrcoef(p.ravel(), t.ravel())[0, 1])
    return {
        "n": int(p.shape[0]),
        "cos_mean": float(cos.mean()),
        "cos_median": float(np.median(cos)),
        "mag_ratio": float(pn.mean() / (tn.mean() + 1e-12)),
        "pearson": pearson,
        "r2_centred": r2,
    }


def ridge_fit(x_train: np.ndarray, y_train: np.ndarray, alpha: float):
    x_mu = x_train.mean(axis=0)
    x_sd = x_train.std(axis=0) + 1e-6
    y_mu = y_train.mean(axis=0)
    y_sd = y_train.std(axis=0) + 1e-6
    xz = (x_train - x_mu) / x_sd
    yz = (y_train - y_mu) / y_sd
    gram = xz.T @ xz + alpha * np.eye(xz.shape[1], dtype=np.float64)
    weights = np.linalg.solve(gram, xz.T @ yz)
    return weights, x_mu, x_sd, y_mu, y_sd


def ridge_predict(x_test: np.ndarray, weights: np.ndarray, x_mu: np.ndarray, x_sd: np.ndarray,
                  y_mu: np.ndarray, y_sd: np.ndarray) -> np.ndarray:
    return ((x_test - x_mu) / x_sd) @ weights * y_sd + y_mu


def pair_deltas(features: np.ndarray, targets: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.concatenate([features[:-lag], features[lag:]], axis=1)
    y = targets[lag:] - targets[:-lag]
    return x, y


def aggregate(items: list[dict[str, Any]]) -> dict[str, float]:
    keys = [k for k in items[0] if k not in ("case", "n")] if items else []
    out: dict[str, float] = {"folds": len(items)}
    for key in keys:
        values = [item[key] for item in items
                  if key in item and isinstance(item[key], (int, float)) and math.isfinite(item[key])]
        if values:
            out[key + "_mean"] = float(np.mean(values))
            out[key + "_min"] = float(np.min(values))
            out[key + "_max"] = float(np.max(values))
    return out


def run_probe(data: list[dict[str, Any]], feature_key: str, alpha: float, cv: str,
              shift: int = 0) -> dict[str, Any]:
    cases = [row for row in data if feature_key in row["features"]]
    if cv == "logo":
        folds = [([j for j in range(len(cases)) if j != i], [i]) for i in range(len(cases))]
    else:
        sessions = sorted({row["source"] for row in cases})
        folds = [([j for j, row in enumerate(cases) if row["source"] != session],
                  [j for j, row in enumerate(cases) if row["source"] == session])
                 for session in sessions]

    fold_metrics: list[dict[str, Any]] = []
    for train_idx, test_idx in folds:
        x_train_parts, y_train_parts = [], []
        for i in train_idx:
            row = cases[i]
            x, y = pair_deltas(row["features"][feature_key], row["mel"], LAG)
            active = row["active_pair"]
            if shift:
                x = np.roll(x, shift, axis=0)
            x_train_parts.append(x[active])
            y_train_parts.append(y[active])
        x_train = np.concatenate(x_train_parts, axis=0)
        y_train = np.concatenate(y_train_parts, axis=0)
        weights, x_mu, x_sd, y_mu, y_sd = ridge_fit(x_train, y_train, alpha)
        for i in test_idx:
            row = cases[i]
            x, y = pair_deltas(row["features"][feature_key], row["mel"], LAG)
            if shift:
                x = np.roll(x, shift, axis=0)
            pred = ridge_predict(x, weights, x_mu, x_sd, y_mu, y_sd)
            fold_metrics.append({"case": row["id"], **delta_metrics(pred, y, row["active_pair"], row["scale"])})
    return {
        "feature": feature_key,
        "alpha": alpha,
        "cv": cv,
        "shift_frames": shift,
        "folds": fold_metrics,
        "summary": aggregate(fold_metrics),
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

    decoders: dict[str, Any] = {}
    decoder_meta: dict[str, Any] = {}
    for name, rel in DECODERS.items():
        model, encoder_id = _load_mel_decoder(root / rel, torch.device("cpu"))
        decoders[name] = model
        decoder_meta[name] = {"path": str(root / rel), "sha256": sha256_file(root / rel), "encoder_id": encoder_id}

    data: list[dict[str, Any]] = []
    with torch.inference_mode():
        for row in rows:
            audio = Path(row["audio"])
            if sha256_file(audio) != row["sha256"]:
                raise SystemExit(f"audio digest changed: {audio}")
            enc_wave, mel_wave = load_clean_waveforms(audio)
            mel = vocoder.feature_extractor(mel_wave.unsqueeze(0)).transpose(1, 2)[0].numpy().astype(np.float64)
            wave_lengths = torch.tensor([enc_wave.numel()])
            f12, feature_lengths = layer12(enc_wave.unsqueeze(0), wave_lengths)
            f6, _ = layer6(enc_wave.unsqueeze(0), wave_lengths)
            feats = {
                "layer12": align_features(f12, feature_lengths, mel.shape[0]).squeeze(0).numpy().astype(np.float64),
                "layer6": align_features(f6, feature_lengths, mel.shape[0]).squeeze(0).numpy().astype(np.float64),
            }
            feats["layer12+6"] = np.concatenate([feats["layer12"], feats["layer6"]], axis=1)
            mel_lengths = torch.tensor([mel.shape[0]])
            preds: dict[str, np.ndarray] = {}
            for name, model in decoders.items():
                features = f6 if name == "middle_256_l6" else f12
                pred = model(features, feature_lengths, mel_lengths,
                             first_frame_seconds=base.first_frame_seconds,
                             frame_step_seconds=base.frame_step_seconds)
                preds[name] = pred.squeeze(0).numpy().astype(np.float64)
            rms = mel_rms_frames(mel_wave, mel.shape[0])
            active = rms >= 0.1 * float(np.max(rms))
            data.append({
                "id": row.get("id") or row["pcm_sha256"][:12],
                "source": row["source"],
                "text": row["text"],
                "audio": str(audio),
                "audio_sha256": row["sha256"],
                "mel": mel,
                "features": feats,
                "predictions": preds,
                "rms": rms,
                "active": active,
                "active_pair": active[:-LAG] & active[LAG:],
                "active_frac": float(active.mean()),
                "duration_s": float(mel_wave.numel() / MEL_RATE),
            })

    all_mel = np.concatenate([row["mel"] for row in data], axis=0)
    scale = all_mel.std(axis=0) + 1e-6
    for row in data:
        row["scale"] = scale

    results: dict[str, Any] = {"cases": [], "probes": [], "decoders": {}, "distribution": {}}

    # A. Probes.
    for feature_key in ("layer12", "layer6", "layer12+6"):
        for cv in ("logo", "loso"):
            results["probes"].append(run_probe(data, feature_key, ALPHA, cv))
    for alpha in ALPHAS:
        if alpha != ALPHA:
            results["probes"].append(run_probe(data, "layer12", alpha, "logo"))
    results["probes"].append(run_probe(data, "layer12", ALPHA, "logo", shift=SHIFT_FRAMES))

    # Smoothed-Mel reference: how much frame change survives a 5-frame average.
    smooth_metrics = []
    for row in data:
        smooth = moving_average(row["mel"], SMOOTH_WINDOW)
        smooth_delta = smooth[LAG:] - smooth[:-LAG]
        true_delta = row["mel"][LAG:] - row["mel"][:-LAG]
        smooth_metrics.append({"case": row["id"], **delta_metrics(smooth_delta, true_delta, row["active_pair"], scale)})
    results["smoothing_reference"] = {"window": SMOOTH_WINDOW, "folds": smooth_metrics, "summary": aggregate(smooth_metrics)}

    # E1 + decoder frame-change metrics.
    q01 = np.quantile(all_mel, 0.01, axis=0)
    q99 = np.quantile(all_mel, 0.99, axis=0)
    for name in decoders:
        per_case = []
        for row in data:
            pred = row["predictions"][name]
            true = row["mel"]
            bias = (pred - true).mean(axis=0)
            std_ratio = pred.std(axis=0) / (true.std(axis=0) + 1e-9)
            dp = pred[LAG:] - pred[:-LAG]
            dtv = true[LAG:] - true[:-LAG]
            d_mag_ratio = np.abs(dp).mean(axis=0) / (np.abs(dtv).mean(axis=0) + 1e-9)
            outside = ((pred < q01) | (pred > q99)).mean(axis=0)
            true_outside = ((true < q01) | (true > q99)).mean(axis=0)
            quiet = row["rms"] < 0.1 * float(np.max(row["rms"]))
            quiet_delta = None
            if quiet.sum() >= 2:
                q_pred = np.logaddexp.reduce(pred[quiet], axis=1)
                q_true = np.logaddexp.reduce(true[quiet], axis=1)
                quiet_delta = float(np.mean(q_pred - q_true))
            delta = delta_metrics(dp, dtv, row["active_pair"], scale)
            per_case.append({
                "case": row["id"],
                "bias_median": float(np.median(bias)),
                "bias_abs_median": float(np.median(np.abs(bias))),
                "bias_low_abs_median": float(np.median(np.abs(bias[:33]))),
                "bias_mid_abs_median": float(np.median(np.abs(bias[33:66]))),
                "bias_high_abs_median": float(np.median(np.abs(bias[66:]))),
                "std_ratio_median": float(np.median(std_ratio)),
                "delta_mag_ratio_median": float(np.median(d_mag_ratio)),
                "outside_frac_median": float(np.median(outside)),
                "outside_frac_max": float(np.max(outside)),
                "true_outside_frac_median": float(np.median(true_outside)),
                "quiet_log_energy_bias": quiet_delta,
                **delta,
            })
        results["decoders"][name] = {
            "meta": decoder_meta[name],
            "cases": per_case,
            "summary": aggregate(per_case),
            "band_bias": {f"case{row['id']}": (row["predictions"][name] - row["mel"]).mean(axis=0).tolist() for row in data},
            "band_delta_mag_ratio": {
                f"case{row['id']}": (
                    np.abs(row["predictions"][name][LAG:] - row["predictions"][name][:-LAG]).mean(axis=0)
                    / (np.abs(row["mel"][LAG:] - row["mel"][:-LAG]).mean(axis=0) + 1e-9)
                ).tolist() for row in data
            },
        }

    results["distribution"] = {
        "mel_shape": [int(all_mel.shape[0]), int(all_mel.shape[1])],
        "mel_mean": float(all_mel.mean()),
        "mel_std": float(all_mel.std()),
        "active_fraction_by_case": {row["id"]: row["active_frac"] for row in data},
        "true_tail_fraction": float(np.mean(((all_mel < q01) | (all_mel > q99)))),
    }

    for row in data:
        results["cases"].append({
            "id": row["id"],
            "source": row["source"],
            "text": row["text"],
            "duration_s": row["duration_s"],
            "mel_frames": int(row["mel"].shape[0]),
            "active_fraction": row["active_frac"],
            "audio_sha256": row["audio_sha256"],
        })

    result = {
        "task": "HuBERT direct-path read-only diagnostics: feature readability (A) and predicted-vs-true Mel distribution (E1)",
        "generated_utc": utcnow(),
        "root": str(root),
        "cases_file": str(cases_path),
        "cases_sha256": sha256_file(cases_path),
        "hubert": {"path": str(root / HUBERT_REL), "content_id": base.content_id,
                   "first_frame_seconds": base.first_frame_seconds, "frame_step_seconds": base.frame_step_seconds},
        "decoders": decoder_meta,
        "parameters": {"lag_frames": LAG, "lag_ms": LAG * MEL_HOP * 1000 / MEL_RATE, "alpha": ALPHA,
                       "alphas": list(ALPHAS), "shift_frames": SHIFT_FRAMES, "smooth_window": SMOOTH_WINDOW},
        "results": results,
        "limitations": [
            "Nine development segments, four sessions, 33.344 s; not a final acceptance set.",
            "Ridge probes are linear readouts; a low score means the information is not linearly decodable from these features, not that it is absent under every readout.",
            "Decoder predictions are the existing fixed 24,000-step checkpoints; no retraining.",
            "Log-Mel and frame-difference metrics are objective proxies; they do not replace listening.",
            "Leave-one-case-out probes share speaker and recording conditions across folds; leave-one-session-out is the stricter view.",
        ],
    }
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({
        "out": str(out),
        "cases": len(data),
        "probe_summaries": [
            {"feature": p["feature"], "cv": p["cv"], "alpha": p["alpha"], "shift": p["shift_frames"],
             **{k: p["summary"].get(k) for k in ("cos_mean_mean", "mag_ratio_mean", "pearson_mean", "r2_centred_mean")}}
            for p in results["probes"]
        ],
        "decoder_summaries": {
            name: {k: v["summary"].get(k) for k in ("cos_mean_mean", "mag_ratio_mean",
                                                    "delta_mag_ratio_median_mean", "outside_frac_median_mean")}
            for name, v in results["decoders"].items()
        },
    }, ensure_ascii=False, indent=1))
    layer12.close()
    layer6.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
