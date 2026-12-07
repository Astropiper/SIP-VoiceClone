#!/usr/bin/env python3
"""Feature-level evaluation for a direct or full-rank flow candidate."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import unicodedata
from pathlib import Path

import torch

ROOT = Path("/data/wsl/语音信息合成")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE),
    str(ROOT / "实验/第二步开发试跑-YxdwIB"),
    str(ROOT / "程序/SIP-VoiceClone"),
]
from features import LayerEncoder  # noqa: E402
from tts.data import load_clean_waveforms  # noqa: E402
from tts.hubert import load_hubert  # noqa: E402
from tts.text import TextVocabulary, UNK_ID  # noqa: E402


def chars(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c)[0] in "LN")


def load_model(checkpoint: Path, cache_path: Path, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    if state["cache_sha256"] != __import__("hashlib").sha256(cache_path.read_bytes()).hexdigest():
        raise SystemExit("checkpoint/cache mismatch")
    config = state["config"]
    if "field_width" in config:
        from condition_model_fullrank import Config, Model
    else:
        from condition_model_detail import Config, Model
    model = Model(Config(**config), cache["center"], cache["scale"]).to(device).eval()
    model.load_state_dict(state["model"], strict=True)
    vocab = TextVocabulary(cache["vocab"])
    return model, vocab, state, cache


def stats(prediction: torch.Tensor, target: torch.Tensor) -> dict:
    x = prediction.float()
    y = target.float()
    xc = x - x.mean(0, keepdim=True)
    yc = y - y.mean(0, keepdim=True)
    sx = torch.linalg.svdvals(xc)
    sy = torch.linalg.svdvals(yc)
    ex = sx**2
    ey = sy**2

    def participation(values):
        return float((values.sum() ** 2) / (values.square().sum() + 1e-12))

    def rank95(values):
        cumulative = torch.cumsum(values, 0) / values.sum()
        return int((cumulative < 0.95).sum() + 1)

    variance_x = x.var(0, unbiased=False)
    variance_y = y.var(0, unbiased=False)
    mask = variance_y > 1e-8
    var_ratio = float((variance_x[mask] / variance_y[mask]).mean())
    delta_x = (x[1:] - x[:-1])
    delta_y = (y[1:] - y[:-1])
    delta_ratio = float(delta_x.square().mean().sqrt() / (delta_y.square().mean().sqrt() + 1e-12))
    n = min(x.shape[0], y.shape[0])
    cos_trunc = float(torch.nn.functional.cosine_similarity(x[:n], y[:n], dim=-1).mean())
    xi = torch.nn.functional.interpolate(x.T.unsqueeze(0), size=y.shape[0], mode="linear", align_corners=False).squeeze(0).T
    cos_interp = float(torch.nn.functional.cosine_similarity(xi, y, dim=-1).mean())
    mse_interp = float((xi - y).square().mean())
    return {
        "frames": int(x.shape[0]),
        "true_frames": int(y.shape[0]),
        "duration_ratio": float(x.shape[0] / y.shape[0]),
        "rank_x": int(torch.linalg.matrix_rank(xc)),
        "rank_y": int(torch.linalg.matrix_rank(yc)),
        "pr_x": participation(ex),
        "pr_y": participation(ey),
        "rank95_x": rank95(ex),
        "rank95_y": rank95(ey),
        "var_ratio": var_ratio,
        "delta_ratio": delta_ratio,
        "cos_trunc": cos_trunc,
        "cos_interp": cos_interp,
        "mse_interp": mse_interp,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(args.device)
    model, vocab, state, cache = load_model(args.checkpoint, args.cache, device)
    arm = state.get("arm", "direct")
    hub = LayerEncoder(load_hubert(ROOT / "模型/chinese-hubert-base-fce03754", device), 12)
    cases = [json.loads(line) for line in (ROOT / "实验/整句续练对照-001/cases.jsonl").read_text().splitlines() if line.strip()]
    if args.limit:
        cases = cases[: args.limit]
    rows = []
    for index, case in enumerate(cases, 1):
        waveform, _ = load_clean_waveforms(Path(case["audio"]))
        with torch.inference_mode():
            true, length = hub(waveform.unsqueeze(0).to(device), torch.tensor([waveform.numel()], device=device))
            true = true[0, : int(length)].float()
            ids = vocab.encode(chars(case["text"]))
            tokens = torch.tensor([ids], device=device)
            features, frames, hit, durations, borrowed = model.generate(
                tokens, torch.tensor([len(ids)], device=device), arm, cap=640
            )
            prediction = features[0, : int(frames)].float()
        result = stats(prediction, true)
        result.update({"case": index, "text": case["text"], "hit_limit": bool(hit), "unknown_tokens": int(sum(t == UNK_ID for t in ids))})
        rows.append(result)
        print(json.dumps({"case": index, **result}, ensure_ascii=False), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    keys = ("var_ratio", "delta_ratio", "pr_x", "rank95_x", "duration_ratio", "cos_interp", "mse_interp")
    summary = {
        "checkpoint": str(args.checkpoint),
        "arm": arm,
        "cases": len(rows),
        "median": {key: statistics.median(row[key] for row in rows) for key in keys},
        "true_median": {"pr_y": statistics.median(row["pr_y"] for row in rows),
                        "rank95_y": statistics.median(row["rank95_y"] for row in rows)},
        "min": {key: min(row[key] for row in rows) for key in keys},
        "hit_limit": sum(bool(row["hit_limit"]) for row in rows),
        "unknown_tokens": sum(row["unknown_tokens"] for row in rows),
    }
    args.out.with_name(args.out.stem + "_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
