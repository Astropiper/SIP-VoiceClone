#!/usr/bin/env python3
"""Measure band balance and short-time spectral variation on rendered tracks.

Reads render/full/{split}/{id}-{original,reference,prediction,old}.wav and writes
one JSON record per clip plus an aggregate JSON. CPU only; no model inference.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 24000
N_FFT = 768          # 32 ms
HOP = 240            # 10 ms
LAG = 2              # ~21.3 ms, same as the earlier nine-clip diagnostic
BANDS = ((0, 300), (300, 2000), (2000, 4000), (4000, 8000))
TRACKS = ("original", "reference", "prediction", "old")


def read_24k(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        gcd = np.gcd(int(sr), SR)
        audio = resample_poly(audio, SR // gcd, sr // gcd).astype(np.float32)
    return audio


def frame_rms(audio: np.ndarray) -> np.ndarray:
    # centered frames, same time base as librosa.stft
    pad = N_FFT // 2
    padded = np.pad(audio, (pad, pad), mode="reflect")
    frames = librosa.util.frame(padded, frame_length=N_FFT, hop_length=HOP)
    return np.sqrt(np.mean(frames * frames, axis=0) + 1e-12)


def active_mask(audio: np.ndarray) -> np.ndarray:
    rms = frame_rms(audio)
    if rms.size == 0:
        return np.zeros(0, dtype=bool)
    top = np.percentile(rms, 80)
    return rms >= max(top * 0.1, 1e-6)


def stft_mag(audio: np.ndarray) -> np.ndarray:
    spec = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP, window="hann", center=True)
    return np.abs(spec)


def band_props(mag: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    if mask.sum() == 0:
        return {f"{lo}-{hi}": float("nan") for lo, hi in BANDS}
    power = mag[:, mask] ** 2
    out = {}
    total = np.zeros(mask.sum(), dtype=np.float64)
    for lo, hi in BANDS:
        total += power[(freqs >= lo) & (freqs < hi)].sum(axis=0)
    for lo, hi in BANDS:
        part = power[(freqs >= lo) & (freqs < hi)].sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"{lo}-{hi}"] = float(np.mean(part / np.maximum(total, 1e-20)))
    return out


def temporal_variation(mag: np.ndarray, mask: np.ndarray, band: tuple[int, int]) -> float:
    """Mean absolute change of the per-frame spectral shape at lag LAG.

    Shape is the log magnitude with each frame's band-mean removed, so this is
    not a loudness change. Only frame pairs where both ends are active count.
    """
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    sel = (freqs >= band[0]) & (freqs < band[1])
    if sel.sum() == 0:
        return float("nan")
    logmag = 20.0 * np.log10(np.maximum(mag[sel], 1e-8))
    logmag = logmag - logmag.mean(axis=0, keepdims=True)
    left = np.arange(logmag.shape[1] - LAG)
    keep = mask[left] & mask[left + LAG]
    if keep.sum() == 0:
        return float("nan")
    diff = np.abs(logmag[:, left + LAG] - logmag[:, left])
    return float(np.mean(diff[:, keep]))


def analyze_clip(job: tuple[str, str, Path]) -> dict:
    split, clip_id, folder = job
    folder = Path(folder)
    tracks = {name: read_24k(folder / f"{clip_id}-{name}.wav") for name in TRACKS}
    length = min(len(audio) for audio in tracks.values())
    tracks = {name: audio[:length] for name, audio in tracks.items()}
    mask = active_mask(tracks["original"])
    if mask.sum() < 5:
        mask = active_mask(tracks["reference"])
    mags = {name: stft_mag(audio) for name, audio in tracks.items()}
    n = min(m.shape[1] for m in mags.values())
    mags = {name: m[:, :n] for name, m in mags.items()}
    mask = mask[:n]
    if mask.sum() < 5:
        mask = np.ones(n, dtype=bool)
    record = {
        "split": split,
        "id": clip_id,
        "duration_s": round(length / SR, 4),
        "active_frames": int(mask.sum()),
        "tracks": {},
    }
    for name, mag in mags.items():
        record["tracks"][name] = {
            "band_props": band_props(mag, mask),
            "variation_2_4k": temporal_variation(mag, mask, (2000, 4000)),
            "variation_4_8k": temporal_variation(mag, mask, (4000, 8000)),
            "variation_300_8k": temporal_variation(mag, mask, (300, 8000)),
        }
    return record


def aggregate(records: list[dict]) -> dict:
    out = {}
    for split in sorted({r["split"] for r in records}):
        rows = [r for r in records if r["split"] == split]
        split_out = {"clips": len(rows), "tracks": {}}
        for name in TRACKS:
            weights = np.array([r["active_frames"] for r in rows], dtype=np.float64)
            tracks = [r["tracks"][name] for r in rows]
            vals = {}
            for key in ("0-300", "300-2000", "2000-4000", "4000-8000"):
                arr = np.array([t["band_props"][key] for t in tracks], dtype=np.float64)
                ok = np.isfinite(arr)
                vals[f"band_{key}"] = float(np.average(arr[ok], weights=weights[ok]))
            for key in ("variation_2_4k", "variation_4_8k", "variation_300_8k"):
                arr = np.array([t[key] for t in tracks], dtype=np.float64)
                ok = np.isfinite(arr)
                vals[key] = float(np.average(arr[ok], weights=weights[ok]))
            # relative to the reference track, per clip, then frame-weighted
            rel = {}
            for key in ("2000-4000", "4000-8000", "0-300"):
                arr = np.array([
                    np.log10(max(t["band_props"][key], 1e-20) / max(r["tracks"]["reference"]["band_props"][key], 1e-20)) * 10
                    for r, t in zip(rows, tracks)
                ])
                ok = np.isfinite(arr)
                rel[f"band_{key}_vs_reference_db"] = float(np.average(arr[ok], weights=weights[ok]))
            for key in ("variation_2_4k", "variation_4_8k", "variation_300_8k"):
                ratios, pair_weights = [], []
                for r, t, w in zip(rows, tracks, weights):
                    ref = r["tracks"]["reference"][key]
                    val = t[key]
                    if np.isfinite(val) and np.isfinite(ref) and ref > 0:
                        ratios.append(val / ref)
                        pair_weights.append(w)
                rel[f"{key}_vs_reference"] = (
                    float(np.average(ratios, weights=pair_weights)) if ratios else float("nan")
                )
            split_out["tracks"][name] = {**vals, **rel}
        # save a compact per-bin summary on the same clips
        split_out["bins"] = {}
        for lo, hi in ((0, 3), (3, 5), (5, 8), (8, 12)):
            sel = [r for r in rows if lo <= r["duration_s"] < hi] if hi < 12 else [r for r in rows if r["duration_s"] >= 8]
            if not sel:
                continue
            bins = {"clips": len(sel), "tracks": {}}
            for name in TRACKS:
                arr = np.array([r["tracks"][name]["variation_300_8k"] for r in sel], dtype=np.float64)
                band = np.array([r["tracks"][name]["band_props"]["4000-8000"] for r in sel], dtype=np.float64)
                bins["tracks"][name] = {
                    "variation_300_8k": float(np.nanmean(arr)),
                    "band_4000-8000": float(np.nanmean(band)),
                }
            split_out["bins"][f"{lo}-{hi}s" if hi < 12 else "8-12s"] = bins
        out[split] = split_out
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", default="test")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    jobs = []
    for split in args.splits.split(","):
        folder = args.render / split
        for path in sorted(folder.glob("*-original.wav")):
            clip_id = path.name[: -len("-original.wav")]
            jobs.append((split, clip_id, folder))
    print(f"clips: {len(jobs)}", flush=True)

    if args.workers <= 1:
        records = [analyze_clip(job) for job in jobs]
    else:
        with mp.Pool(args.workers) as pool:
            records = []
            for i, rec in enumerate(pool.imap_unordered(analyze_clip, jobs), 1):
                records.append(rec)
                if i % 50 == 0:
                    print(f"  {i}/{len(jobs)}", flush=True)
    records.sort(key=lambda r: (r["split"], r["id"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    agg_path = args.out.with_name(args.out.stem + "-summary.json")
    agg_path.write_text(json.dumps(aggregate(records), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out} and {agg_path}", flush=True)


if __name__ == "__main__":
    main()
