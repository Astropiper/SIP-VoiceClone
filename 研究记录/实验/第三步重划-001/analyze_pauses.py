#!/usr/bin/env python3
"""Measure pause noise on rendered tracks, CPU only.

Pause frames are selected from the original 16 kHz audio: frame RMS <= -45 dBFS
for at least 5 consecutive 32 ms frames. For every track we compare the mean
pause energy with the mean speech energy of the same track (relative dB) and
report the absolute pause level. This mirrors the nine-clip diagnostic's
"pause energy" column but covers all 569 test clips.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 24000
N_FFT = 768
HOP = 240
TRACKS = ("original", "reference", "prediction", "old")


def read_24k(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        gcd = np.gcd(int(sr), SR)
        audio = resample_poly(audio, SR // gcd, sr // gcd).astype(np.float32)
    return audio


def rms_frames(audio: np.ndarray) -> np.ndarray:
    pad = N_FFT // 2
    padded = np.pad(audio, (pad, pad), mode="reflect")
    frames = librosa.util.frame(padded, frame_length=N_FFT, hop_length=HOP)
    return np.sqrt(np.mean(frames * frames, axis=0) + 1e-12)


def runs(mask: np.ndarray, minimum: int) -> np.ndarray:
    out = np.zeros_like(mask, dtype=bool)
    start = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if i - start >= minimum:
                out[start:i] = True
            start = None
    if start is not None and len(mask) - start >= minimum:
        out[start:] = True
    return out


def analyze(job: tuple[str, str, Path]) -> dict:
    split, clip_id, folder = job
    folder = Path(folder)
    tracks = {name: read_24k(folder / f"{clip_id}-{name}.wav") for name in TRACKS}
    length = min(len(audio) for audio in tracks.values())
    tracks = {name: audio[:length] for name, audio in tracks.items()}
    rms = {name: rms_frames(audio) for name, audio in tracks.items()}
    n = min(len(v) for v in rms.values())
    rms = {name: v[:n] for name, v in rms.items()}
    original_db = 20 * np.log10(np.maximum(rms["original"], 1e-20))
    pause = runs(original_db <= -45.0, 5)
    speech = runs(original_db >= max(np.percentile(original_db, 80) - 20.0, -50.0), 5)
    record = {
        "split": split,
        "id": clip_id,
        "duration_s": round(length / SR, 4),
        "pause_frames": int(pause.sum()),
        "speech_frames": int(speech.sum()),
        "tracks": {},
    }
    for name, values in rms.items():
        if pause.sum() >= 3 and speech.sum() >= 3:
            pause_power = float(np.mean(values[pause] ** 2))
            speech_power = float(np.mean(values[speech] ** 2))
            record["tracks"][name] = {
                "pause_rel_db": 10 * np.log10(max(pause_power, 1e-30) / max(speech_power, 1e-30)),
                "pause_abs_dbfs": 10 * np.log10(max(pause_power, 1e-30)),
            }
    return record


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
            jobs.append((split, path.name[: -len("-original.wav")], folder))
    print(f"clips: {len(jobs)}", flush=True)
    with mp.Pool(args.workers) as pool:
        records = list(pool.imap_unordered(analyze, jobs))
    records.sort(key=lambda r: (r["split"], r["id"]))
    with args.out.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {}
    for split in sorted({r["split"] for r in records}):
        rows = [r for r in records if r["split"] == split and r["pause_frames"] >= 3]
        summary[split] = {"clips": len(rows), "tracks": {}, "deltas": {}}
        for name in TRACKS:
            vals = np.array([r["tracks"][name]["pause_rel_db"] for r in rows if name in r["tracks"]])
            absdb = np.array([r["tracks"][name]["pause_abs_dbfs"] for r in rows if name in r["tracks"]])
            summary[split]["tracks"][name] = {
                "pause_rel_db_median": float(np.median(vals)),
                "pause_abs_dbfs_median": float(np.median(absdb)),
            }
        for name in ("prediction", "old", "original"):
            diffs = np.array([
                r["tracks"][name]["pause_rel_db"] - r["tracks"]["reference"]["pause_rel_db"]
                for r in rows
                if name in r["tracks"] and "reference" in r["tracks"]
            ])
            summary[split]["deltas"][f"{name}_minus_reference_db"] = {
                "median": float(np.median(diffs)),
                "mean": float(np.mean(diffs)),
                "p90": float(np.percentile(diffs, 90)),
                "frac_gt_3db": float(np.mean(diffs > 3.0)),
            }
    args.out.with_name(args.out.stem + "-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
