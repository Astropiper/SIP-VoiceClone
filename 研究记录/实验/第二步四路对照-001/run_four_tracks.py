#!/usr/bin/env python3
"""Render the four-track text/reducer contrast on the fixed nine development cases.

A  original 24 kHz copy of the real recording
B  real HuBERT layer-12 features -> reducer -> vocoder
C  old text model -> features -> reducer -> vocoder
D  new text model -> features -> reducer -> vocoder

This script never trains.  It writes audio, per-case metrics, a summary, a
labelled showcase page, a blind page, and a private answer key.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import traceback
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path("/data/wsl/语音信息合成")
sys.path[:0] = [
    str(ROOT / "实验/第二步开发试跑-YxdwIB"),
    str(ROOT / "实验/按字生成-T22-001"),
    str(ROOT / "实验/第二步文字接续-PoBen5"),
    str(ROOT / "程序/SIP-VoiceClone"),
    str(ROOT / "程序/UCAS-Speech-Dataset"),
]

import run_text as rt  # noqa: E402
import trial as old  # noqa: E402
from condition_model import Config, Model  # noqa: E402
from features import LayerEncoder  # noqa: E402
from tts.data import load_clean_waveforms  # noqa: E402
from tts.hubert import load_hubert  # noqa: E402
from tts.mel import MEL_HOP, MEL_SAMPLE_RATE, MelDecoder, MelDecoderConfig, load_vocos  # noqa: E402
from tts.text import TextVocabulary, UNK_ID  # noqa: E402
from tts.train import load_checkpoint  # noqa: E402

CASES = ROOT / "实验/整句续练对照-001/cases.jsonl"
CASES_SHA = "02f0fa2a31a03ba6f6314282a45508f4053234ecbf4835b9cdf78a2e57a46cc6"
HUBERT = ROOT / "模型/chinese-hubert-base-fce03754"
DECODER = ROOT / "实验/层与还原对照-001/runs/wide/last.pt"
DECODER_SHA = "e11ea519843d6339072b03046011fd57e8d7f77c7f62c9c081d0a01940beabed"
OLD_CKPT = ROOT / "实验/按字生成-T22-001/direct/text-06000.pt"
OLD_SHA = "524450f9498c281038e58fecd078ac3c6ac809dd32465594e70f400a9369975b"
OLD_CACHE = ROOT / "实验/按字对齐-T22-7f3aC9-provenance/aligned-v2-provenance.pt"
NEW_CKPT = ROOT / "实验/新二续练-T23-001/coverage-expanded/text-06000.pt"
NEW_SHA = "a0cbaeada2c6d4687232c60309ad319e228291186948c262431e6ef1afc8f208"
NEW_CACHE = ROOT / "实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt"
SPEAKER_MODEL = ROOT / "模型/campplus"
SPEAKER_TEMPLATE = ROOT / "程序/UCAS-Speech-Dataset/说话声纹.json"
DOCKER_IMAGE = "sha256:647d7bb04632b49ff12a9716856f087cfb8171f4f42d9d11f8f06b5c1c3399b4"

CAP = 640
FRAME_STEP_SECONDS = 320 / 16000
TRACKS = {
    "A_original": "A 原音",
    "B_real_features": "B 真实特征→③",
    "C_old_text": "C 旧②→③",
    "D_new_text": "D 新②→③",
}
TRACK_ORDER = list(TRACKS)
PAUSE_FRAME_MS = 20.0
PAUSE_HOP_MS = 10.0
PAUSE_REL_DB = 30.0
PAUSE_FLOOR_DB = -45.0
PAUSE_MIN_S = 0.10
PAUSE_MIN_S_ALT = 0.20
TARGET_RMS_DBFS = -20.0
TARGET_PEAK_DBFS = -1.0


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )




def strip_punctuation(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(c for c in normalized if unicodedata.category(c)[0] in "LN")


def punctuation_count(text: str) -> int:
    return sum(unicodedata.category(c).startswith("P") for c in unicodedata.normalize("NFKC", text))


def read_mono(path: Path, target_rate: int) -> np.ndarray:
    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError(f"empty audio: {path}")
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    if rate != target_rate:
        try:
            import librosa

            mono = librosa.resample(mono, orig_sr=rate, target_sr=target_rate)
        except Exception:
            import torchaudio.functional as torch_audio

            mono = torch_audio.resample(
                torch.from_numpy(np.ascontiguousarray(mono)), rate, target_rate
            ).numpy()
    return np.ascontiguousarray(mono, dtype=np.float32)


def loudness_match(data: np.ndarray) -> np.ndarray:
    if data.size == 0:
        return data.astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
    peak = float(np.max(np.abs(data)))
    if rms < 1e-8 or peak < 1e-8:
        return np.zeros_like(data)
    gain = 10.0 ** (TARGET_RMS_DBFS / 20.0) / rms
    ceiling = 10.0 ** (TARGET_PEAK_DBFS / 20.0) / peak
    return np.ascontiguousarray(data * min(gain, ceiling), dtype=np.float32)


def frame_rms(data: np.ndarray, rate: int) -> tuple[np.ndarray, float]:
    frame = int(round(rate * PAUSE_FRAME_MS / 1000.0))
    hop = int(round(rate * PAUSE_HOP_MS / 1000.0))
    values = np.asarray(data, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return np.zeros(0, dtype=np.float64), hop / rate
    if values.size < frame:
        values = np.pad(values, (0, frame - values.size))
    frames = np.lib.stride_tricks.sliding_window_view(values, frame)[::hop]
    return np.sqrt(np.mean(np.square(frames), axis=1)), hop / rate


def pause_metrics(path: Path, min_pause: float) -> dict:
    data, rate = sf.read(str(path), dtype="float64", always_2d=True)
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError(f"empty audio: {path}")
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    energies, step = frame_rms(mono, rate)
    if energies.size == 0:
        return {
            "silent": True,
            "duration_s": 0.0,
            "pause_count": 0,
            "pauses_s": [],
            "longest_pause_s": 0.0,
            "pause_ratio": 0.0,
            "leading_silence_s": 0.0,
            "trailing_silence_s": 0.0,
            "speech_span_s": 0.0,
            "threshold_dbfs": None,
            "speech_level_dbfs": None,
        }
    db = 20.0 * np.log10(np.maximum(energies, 1e-12))
    speech_level = float(np.percentile(db, 95))
    threshold = max(speech_level - PAUSE_REL_DB, PAUSE_FLOOR_DB)
    voiced = db > threshold
    indices = np.flatnonzero(voiced)
    duration = float(mono.size) / rate
    if indices.size == 0:
        return {
            "silent": True,
            "duration_s": duration,
            "pause_count": 0,
            "pauses_s": [],
            "longest_pause_s": 0.0,
            "pause_ratio": 0.0,
            "leading_silence_s": duration,
            "trailing_silence_s": 0.0,
            "speech_span_s": 0.0,
            "threshold_dbfs": threshold,
            "speech_level_dbfs": speech_level,
        }
    onset = float(indices[0]) * step
    offset = float(indices[-1] + 1) * step
    pauses = []
    start = None
    for index in range(int(indices[0]), int(indices[-1]) + 1):
        if not voiced[index] and start is None:
            start = index
        elif voiced[index] and start is not None:
            length = float(index - start) * step
            if length >= min_pause:
                pauses.append(length)
            start = None
    span = max(offset - onset, 1e-9)
    total_pause = float(sum(pauses))
    return {
        "silent": False,
        "duration_s": duration,
        "pause_count": len(pauses),
        "pauses_s": [round(value, 4) for value in pauses],
        "longest_pause_s": float(max(pauses)) if pauses else 0.0,
        "pause_ratio": total_pause / span,
        "leading_silence_s": onset,
        "trailing_silence_s": max(duration - offset, 0.0),
        "speech_span_s": span,
        "threshold_dbfs": threshold,
        "speech_level_dbfs": speech_level,
    }


def rms_peak(path: Path) -> tuple[float, float]:
    data, _ = sf.read(str(path), dtype="float64", always_2d=True)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    rms = float(np.sqrt(np.mean(np.square(mono))))
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    return rms, peak


def dbfs(value: float) -> float | None:
    return None if value <= 1e-12 else float(20.0 * math.log10(value))


class Speaker:
    def __init__(self):
        from voicedata.adapters.campplus import CampplusAdapter
        from voicedata.sv import load_templates

        class _Config:
            def model_dir(self, name: str) -> Path:
                if name != "sv":
                    raise KeyError(name)
                return SPEAKER_MODEL

            def device(self) -> str:
                return "cpu"

            def get(self, key: str, default=None):
                return default

        self.adapter = CampplusAdapter(_Config())
        self.adapter.load()
        self.templates = load_templates(SPEAKER_TEMPLATE)

    def cosine(self, path: Path, temporary: Path) -> float:
        wave = loudness_match(read_mono(path, 16000))
        target = temporary / f"{path.stem}.wav"
        sf.write(str(target), wave, 16000, subtype="PCM_16")
        embedding = self.adapter.embed([str(target)])[0]
        if not np.isfinite(embedding).all():
            raise ValueError(f"invalid speaker embedding: {path}")
        return float(np.clip(self.templates @ embedding, -1.0, 1.0).max())


def load_text_model(checkpoint: Path, cache_path: Path, device: torch.device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    if sha256_file(cache_path) != state["cache_sha256"]:
        raise ValueError(f"cache digest mismatch: {cache_path}")
    model = Model(Config(**state["config"]), cache["center"], cache["scale"]).to(device).eval()
    model.load_state_dict(state["model"], strict=True)
    tokens = list(cache["vocab"])
    inactive = 0
    if "active_token_ids" in state:
        active = {int(value) for value in state["active_token_ids"]}
        inactive = sum(1 for index in range(2, len(tokens)) if index not in active)
        tokens = [
            token if index < 2 or index in active else f"<inactive:{index}>"
            for index, token in enumerate(tokens)
        ]
    vocab = TextVocabulary(tokens)
    return model, vocab, state, cache, inactive


@torch.inference_mode()
def generate_text(model, vocab, text: str, device: torch.device):
    stripped = strip_punctuation(text)
    ids = vocab.encode(stripped)
    tokens = torch.tensor([ids], device=device, dtype=torch.long)
    lengths = torch.tensor([len(ids)], device=device, dtype=torch.long)
    features, frames, hit_limit, durations, borrowed = model.generate(
        tokens, lengths, "direct", cap=CAP
    )
    if borrowed:
        raise ValueError("text generation unexpectedly borrowed durations")
    return {
        "features": features,
        "frames": int(frames),
        "hit_limit": bool(hit_limit),
        "durations": durations[0].detach().cpu().tolist(),
        "ids": ids,
        "stripped": stripped,
        "punctuation_removed": punctuation_count(text),
        "unknown_tokens": int(sum(token == UNK_ID for token in ids)),
    }


@torch.inference_mode()
def render_features(decoder, vocoder, features, frames: int, path: Path, mel_lengths=None):
    if frames <= 0:
        raise ValueError("empty feature sequence")
    length = torch.tensor([frames], device=features.device, dtype=torch.long)
    if mel_lengths is None:
        samples = old.CONTRACT["receptive_field"] + (length - 1) * old.CONTRACT["stride"]
        mel_lengths = samples * MEL_SAMPLE_RATE // (old.CONTRACT["sample_rate"] * MEL_HOP) + 1
    mel = decoder(
        features[:, :frames, :],
        length,
        mel_lengths,
        first_frame_seconds=old.CONTRACT["first_frame_seconds"],
        frame_step_seconds=old.CONTRACT["frame_step_seconds"],
    )
    wave = vocoder.decode(mel.transpose(1, 2).contiguous()).squeeze(0).clamp(-1.0, 1.0)
    if wave.ndim != 1 or not bool(wave.isfinite().all()) or not bool(wave.abs().max() > 0):
        raise ValueError(f"invalid rendered audio: {path}")
    sf.write(str(path), wave.detach().cpu().numpy(), MEL_SAMPLE_RATE, subtype="PCM_16")
    return wave, mel


def summarize(cases: list[dict]) -> dict:
    summary = {"n_cases": len(cases), "tracks": {}, "complete": len(cases) == 9}
    for key in TRACK_ORDER:
        rows = [case["tracks"][key] for case in cases]
        summary["tracks"][key] = {
            "label": TRACKS[key],
            "n": len(rows),
            "speaker_cosine_median": median([row["speaker_cosine"] for row in rows]),
            "speaker_cosine_mean": mean([row["speaker_cosine"] for row in rows]),
            "duration_dev_s_median": median([row["duration_dev_s"] for row in rows]),
            "duration_dev_ratio_median": median([row["duration_dev_ratio"] for row in rows]),
            "pause_count_median": median([row["pause_count"] for row in rows]),
            "pause_count_mean": mean([row["pause_count"] for row in rows]),
            "longest_pause_s_median": median([row["longest_pause_s"] for row in rows]),
            "pause_ratio_median": median([row["pause_ratio"] for row in rows]),
            "pause_count_200ms_median": median([row["pause_count_200ms"] for row in rows]),
            "longest_pause_200ms_s_median": median([row["longest_pause_200ms_s"] for row in rows]),
            "pause_ratio_200ms_median": median([row["pause_ratio_200ms"] for row in rows]),
            "total_duration_s": float(sum(row["duration_s"] for row in rows)),
            "hit_limit_count": int(sum(bool(row.get("hit_limit")) for row in rows)),
            "unknown_token_total": int(sum(row.get("unknown_tokens", 0) for row in rows)),
        }
    summary["notes"] = [
        "A=original 24 kHz copy; B=real HuBERT layer-12 features through the same reducer/vocoder; "
        "C=old 507-row direct text model; D=new 1448-row coverage-expanded direct text model.",
        "Pause metrics exclude leading/trailing silence and count internal gaps >=100 ms; "
        "the 200 ms columns are a sensitivity check.",
        "Speaker cosine is the maximum cosine against the fixed 26-template CAM++ set.",
        "No single aggregate score is computed; the four tracks are reported separately.",
        "C/D text input is punctuation-stripped to match the training frontend; punctuation_removed is recorded.",
    ]
    return summary


def median(values):
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.median(clean)) if clean else None


def mean(values):
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(clean)) if clean else None


def build_pages(out: Path, cases: list[dict], seed: int) -> dict:
    showcase = out / "showcase"
    blind = out / "blind"
    private = out / "private"
    for directory in (showcase, blind, blind / "audio", private):
        directory.mkdir(mode=0o700, exist_ok=False)

    showcase_rows = []
    for case in cases:
        rows = []
        for key in TRACK_ORDER:
            track = case["tracks"][key]
            rows.append(
                "<tr>"
                f"<td>{html.escape(TRACKS[key])}</td>"
                f'<td><audio controls preload="none" src="../{html.escape(track["audio"])}"></audio></td>'
                f"<td>{track['speaker_cosine']:.3f}</td>"
                f"<td>{track['duration_s']:.3f}</td>"
                f"<td>{track['duration_dev_s']:+.3f} s ({track['duration_dev_ratio']:+.1%})</td>"
                f"<td>{track['pause_count']}</td>"
                f"<td>{track['longest_pause_s']:.2f} s</td>"
                f"<td>{track['pause_ratio']:.1%}</td>"
                "</tr>"
            )
        showcase_rows.append(
            "<section>"
            f"<h2>{html.escape(case['case_id'])} · {html.escape(case['source'])}</h2>"
            f"<p class=\"text\">参考文字：{html.escape(case['text'])}</p>"
            "<table><thead><tr><th>轨</th><th>试听</th><th>声纹余弦</th><th>时长 s</th>"
            "<th>时长偏差</th><th>停顿次数</th><th>最长停顿</th><th>停顿占比</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></section>"
        )
    showcase_html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第二步四路对照 · 标注版</title>
<style>
body{{font-family:system-ui,-apple-system,"Noto Sans SC",sans-serif;max-width:1180px;margin:24px auto;padding:0 16px;line-height:1.5;color:#222}}
h1{{font-size:24px}} h2{{font-size:17px;margin:28px 0 8px}} .text{{background:#f5f5f5;padding:10px 12px;border-radius:6px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{border:1px solid #ddd;padding:7px 8px;text-align:left;vertical-align:middle}}
th{{background:#fafafa}} audio{{height:32px;width:260px}}
.note{{color:#555;font-size:13px}}
</style></head><body>
<h1>第二步四路对照 · 标注版</h1>
<p class="note">A=原音；B=真实特征→③；C=旧②→③；D=新②→③。指标分开报告，不合成总分。停顿为去首尾静音后的内部停顿（≥100 ms）。</p>
{''.join(showcase_rows)}
</body></html>
"""
    (showcase / "index.html").write_text(showcase_html, encoding="utf-8")

    rng = random.Random(seed)
    answers = {"seed": seed, "cases": {}}
    blind_rows = []
    for case in cases:
        order = TRACK_ORDER[:]
        rng.shuffle(order)
        mapping = {}
        rows = []
        for index, key in enumerate(order, 1):
            label = f"P{index:02d}"
            mapping[label] = key
            source = out / case["tracks"][key]["audio"]
            target = blind / "audio" / f"{case['case_id']}-{label}.wav"
            shutil.copyfile(source, target)
            rows.append(
                "<tr>"
                f"<td>{label}</td>"
                f'<td><audio controls preload="none" src="audio/{html.escape(case["case_id"])}-{label}.wav"></audio></td>'
                '<td><input type="number" min="1" max="5" step="1" aria-label="评分"></td>'
                '<td><input type="text" aria-label="备注"></td>'
                "</tr>"
            )
        answers["cases"][case["case_id"]] = mapping
        blind_rows.append(
            "<section>"
            f"<h2>{html.escape(case['case_id'])}</h2>"
            f"<p class=\"text\">参考文字：{html.escape(case['text'])}</p>"
            "<table><thead><tr><th>编号</th><th>试听</th><th>评分 1–5</th><th>备注</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></section>"
        )
    blind_html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第二步四路盲听</title>
<style>
body{{font-family:system-ui,-apple-system,"Noto Sans SC",sans-serif;max-width:980px;margin:24px auto;padding:0 16px;line-height:1.5;color:#222}}
h1{{font-size:24px}} h2{{font-size:17px;margin:28px 0 8px}} .text{{background:#f5f5f5;padding:10px 12px;border-radius:6px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{border:1px solid #ddd;padding:7px 8px;text-align:left;vertical-align:middle}}
th{{background:#fafafa}} audio{{height:32px;width:300px}} input[type=number]{{width:64px}} input[type=text]{{width:100%}}
.note{{color:#555;font-size:13px}}
</style></head><body>
<h1>第二步四路盲听</h1>
<p class="note">每段四轨随机排序，P 编号与轨身份无关。先填表，再看 <code>private/</code> 答案。只把本目录交给听评人。</p>
{''.join(blind_rows)}
</body></html>
"""
    (blind / "index.html").write_text(blind_html, encoding="utf-8")

    write_json(private / "answers.json", answers)
    with (private / "答案.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        stream.write("case_id,P01,P02,P03,P04\n")
        for case in cases:
            mapping = answers["cases"][case["case_id"]]
            stream.write(case["case_id"] + "," + ",".join(mapping[f"P{i:02d}"] for i in range(1, 5)) + "\n")
    with (blind / "评分表.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        stream.write("case_id,P01,P02,P03,P04,备注\n")
        for case in cases:
            stream.write(case["case_id"] + ",,,,,\n")
    return {"seed": seed, "showcase": str(showcase / "index.html"), "blind": str(blind / "index.html"),
            "private": str(private / "answers.json")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0, help="0 = all nine cases")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--skip-pages", action="store_true")
    parser.add_argument("--skip-speaker", action="store_true")
    args = parser.parse_args()

    os.umask(0o077)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "audio").exists():
        raise SystemExit(f"refusing to overwrite existing audio directory: {out / 'audio'}")
    audio_dir = out / "audio"
    audio_dir.mkdir(mode=0o700)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    if args.device.startswith("cuda"):
        torch.cuda.set_device(0)
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = None

    started = time.time()
    protocol = {
        "status": "running",
        "started_at": utcnow(),
        "host": "5090-1",
        "docker_image": DOCKER_IMAGE,
        "gpu": gpu_name,
        "device": str(device),
        "limit": args.limit,
        "seed": args.seed,
        "cases": {"path": str(CASES), "sha256": sha256_file(CASES), "expected_sha256": CASES_SHA},
        "models": {
            "hubert": {"path": str(HUBERT)},
            "decoder": {"path": str(DECODER), "sha256": sha256_file(DECODER), "expected_sha256": DECODER_SHA},
            "old_text": {"path": str(OLD_CKPT), "sha256": sha256_file(OLD_CKPT), "expected_sha256": OLD_SHA,
                         "cache": str(OLD_CACHE), "cache_sha256": sha256_file(OLD_CACHE)},
            "new_text": {"path": str(NEW_CKPT), "sha256": sha256_file(NEW_CKPT), "expected_sha256": NEW_SHA,
                         "cache": str(NEW_CACHE), "cache_sha256": sha256_file(NEW_CACHE)},
            "speaker": {"model": str(SPEAKER_MODEL), "template": str(SPEAKER_TEMPLATE),
                        "template_sha256": sha256_file(SPEAKER_TEMPLATE)},
        },
        "feature_contract": old.CONTRACT,
        "generation": {"arm": "direct", "cap": CAP, "frame_step_seconds": FRAME_STEP_SECONDS,
                       "text_policy": "strip_punctuation_before_tokenize"},
        "pause_policy": {"frame_ms": PAUSE_FRAME_MS, "hop_ms": PAUSE_HOP_MS,
                         "relative_db": PAUSE_REL_DB, "floor_dbfs": PAUSE_FLOOR_DB,
                         "min_pause_s": PAUSE_MIN_S, "sensitivity_min_pause_s": PAUSE_MIN_S_ALT,
                         "trim_edges": True},
    }
    if protocol["cases"]["sha256"] != CASES_SHA:
        raise SystemExit("cases.jsonl digest changed")
    if protocol["models"]["decoder"]["sha256"] != DECODER_SHA:
        raise SystemExit("decoder digest changed")
    if protocol["models"]["old_text"]["sha256"] != OLD_SHA:
        raise SystemExit("old text checkpoint digest changed")
    if protocol["models"]["new_text"]["sha256"] != NEW_SHA:
        raise SystemExit("new text checkpoint digest changed")
    write_json(out / "protocol.json", protocol)

    rows = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 9:
        raise SystemExit(f"expected 9 cases, got {len(rows)}")
    if args.limit:
        rows = rows[: args.limit]

    print(json.dumps({"phase": "load_models", "device": str(device)}, ensure_ascii=False), flush=True)
    hub = LayerEncoder(load_hubert(HUBERT, device), 12)
    decoder_state = load_checkpoint(DECODER, "train-mel")
    if decoder_state.get("feature_layer") != 12:
        raise SystemExit("decoder is not bound to layer 12")
    decoder = MelDecoder(MelDecoderConfig(**decoder_state["model_config"])).to(device).eval().requires_grad_(False)
    decoder.load_state_dict(decoder_state["model"], strict=True)
    vocoder = load_vocos().to(device)
    old_model, old_vocab, old_state, old_cache, old_inactive = load_text_model(OLD_CKPT, OLD_CACHE, device)
    new_model, new_vocab, new_state, new_cache, new_inactive = load_text_model(NEW_CKPT, NEW_CACHE, device)
    speaker = None if args.skip_speaker else Speaker()
    protocol["model_metadata"] = {
        "old_text": {"step": old_state["step"], "config": old_state["config"], "rows": len(old_cache["rows"]),
                     "inactive_vocab": old_inactive},
        "new_text": {"step": new_state["step"], "config": new_state["config"], "rows": len(new_cache["rows"]),
                     "inactive_vocab": new_inactive},
        "decoder": {"update": decoder_state.get("update"), "model_config": decoder_state["model_config"],
                    "feature_layer": decoder_state.get("feature_layer")},
    }
    write_json(out / "protocol.json", protocol)

    metrics_stream = (out / "metrics.jsonl").open("x", encoding="utf-8")
    cases = []
    with tempfile.TemporaryDirectory(prefix="four-track-speaker-", dir="/tmp") as temporary:
        temporary_path = Path(temporary)
        for index, row in enumerate(rows, 1):
            case_id = f"{index:04d}"
            source = Path(row["audio"])
            if sha256_file(source) != row["sha256"]:
                raise SystemExit(f"{case_id}: source audio digest changed")
            wav16, wav24 = load_clean_waveforms(source)
            a_path = audio_dir / f"{case_id}-A-original.wav"
            sf.write(str(a_path), wav24.detach().cpu().numpy(), MEL_SAMPLE_RATE, subtype="PCM_16")

            with torch.inference_mode():
                features, feature_lengths = hub(
                    wav16.unsqueeze(0).to(device),
                    torch.tensor([wav16.numel()], device=device, dtype=torch.long),
                )
                true_mel = vocoder.feature_extractor(wav24.unsqueeze(0).to(device)).transpose(1, 2).contiguous()
                b_path = audio_dir / f"{case_id}-B-real-features.wav"
                render_features(
                    decoder, vocoder, features, int(feature_lengths), b_path,
                    mel_lengths=torch.tensor([true_mel.size(1)], device=device, dtype=torch.long),
                )
            old_result = generate_text(old_model, old_vocab, row["text"], device)
            c_path = audio_dir / f"{case_id}-C-old-text.wav"
            with torch.inference_mode():
                render_features(decoder, vocoder, old_result["features"], old_result["frames"], c_path)
            new_result = generate_text(new_model, new_vocab, row["text"], device)
            d_path = audio_dir / f"{case_id}-D-new-text.wav"
            with torch.inference_mode():
                render_features(decoder, vocoder, new_result["features"], new_result["frames"], d_path)

            tracks = {}
            paths = {
                "A_original": a_path,
                "B_real_features": b_path,
                "C_old_text": c_path,
                "D_new_text": d_path,
            }
            durations = {key: sf.info(str(path)).duration for key, path in paths.items()}
            original_duration = durations["A_original"]
            for key in TRACK_ORDER:
                path = {
                    "A_original": a_path,
                    "B_real_features": b_path,
                    "C_old_text": c_path,
                    "D_new_text": d_path,
                }[key]
                pause = pause_metrics(path, PAUSE_MIN_S)
                pause_alt = pause_metrics(path, PAUSE_MIN_S_ALT)
                rms, peak = rms_peak(path)
                track = {
                    "label": TRACKS[key],
                    "audio": str(path.relative_to(out)),
                    "duration_s": durations[key],
                    "duration_dev_s": durations[key] - original_duration,
                    "duration_dev_ratio": (durations[key] - original_duration) / original_duration,
                    "speaker_cosine": None if speaker is None else speaker.cosine(path, temporary_path),
                    "pause_count": pause["pause_count"],
                    "pauses_s": pause["pauses_s"],
                    "longest_pause_s": pause["longest_pause_s"],
                    "pause_ratio": pause["pause_ratio"],
                    "pause_count_200ms": pause_alt["pause_count"],
                    "longest_pause_200ms_s": pause_alt["longest_pause_s"],
                    "pause_ratio_200ms": pause_alt["pause_ratio"],
                    "leading_silence_s": pause["leading_silence_s"],
                    "trailing_silence_s": pause["trailing_silence_s"],
                    "speech_span_s": pause["speech_span_s"],
                    "rms_dbfs": dbfs(rms),
                    "peak_dbfs": dbfs(peak),
                    "silent": pause["silent"],
                }
                if key == "B_real_features":
                    track.update({"feature_frames": int(feature_lengths), "mel_frames": int(true_mel.size(1))})
                if key in ("C_old_text", "D_new_text"):
                    result = old_result if key == "C_old_text" else new_result
                    track.update({
                        "generated_frames": result["frames"],
                        "hit_limit": result["hit_limit"],
                        "text_tokens": len(result["ids"]),
                        "unknown_tokens": result["unknown_tokens"],
                        "punctuation_removed": result["punctuation_removed"],
                        "stripped_text": result["stripped"],
                        "predicted_duration_s": float(sum(result["durations"]) * FRAME_STEP_SECONDS),
                    })
                tracks[key] = track
            case = {
                "case_id": case_id,
                "source": row["source"],
                "segment_id": row["segment_id"],
                "text": row["text"],
                "audio_source": str(source),
                "audio_source_sha256": row["sha256"],
                "duration_original_s": original_duration,
                "tracks": tracks,
            }
            cases.append(case)
            metrics_stream.write(json.dumps(case, ensure_ascii=False, allow_nan=False) + "\n")
            metrics_stream.flush()
            print(json.dumps({"case": case_id, "source": row["source"], "seconds": round(time.time() - started, 1),
                              "frames": {"B": int(feature_lengths), "C": old_result["frames"], "D": new_result["frames"]}},
                             ensure_ascii=False), flush=True)
    metrics_stream.close()

    summary = summarize(cases)
    write_json(out / "summary.json", summary)
    write_json(out / "tracks.json", {"cases": cases})
    if args.skip_speaker:
        write_json(out / "tracks_raw.json", {"cases": cases})
        result = {
            "status": "rendered",
            "exit_code": 0,
            "seconds": round(time.time() - started, 2),
            "n_cases": len(cases),
            "speaker_scored": False,
            "pages": None,
        }
        write_json(out / "exit.json", result)
        print(json.dumps({"RENDERED": True, "n_cases": len(cases), "seconds": result["seconds"]},
                         ensure_ascii=False), flush=True)
        return 0
    pages = None if args.skip_pages else build_pages(out, cases, args.seed)
    result = {
        "status": "completed",
        "exit_code": 0,
        "seconds": round(time.time() - started, 2),
        "n_cases": len(cases),
        "pages": pages,
        "summary": summary,
    }
    write_json(out / "exit.json", result)
    print(json.dumps({"DONE": True, "n_cases": len(cases), "seconds": result["seconds"], "pages": pages},
                     ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
