#!/usr/bin/env python3
"""Fit a small post-hoc duration calibration from text/punctuation features.

The acoustic model is unchanged.  For each training row we take the model's
predicted total duration and regress log(true_total / predicted_total) on
text length, punctuation counts, and predicted rate.  At inference the scale
can be applied to the predicted per-token durations.  Outputs only aggregate
metrics and dev-case predictions.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/data/wsl/语音信息合成')
sys.path[:0] = [str(ROOT / '实验/第二步大数据探索-T28-001/code'),
                str(ROOT / '实验/新二续练-T23-001')]
from score_large import load_model  # noqa: E402

CAP = 640
PARENT = ROOT / '实验/第二步大数据探索-T28-001/runs/expanded-12000/text-12000.pt'
CACHE = ROOT / '实验/第二步大数据探索-T28-001/prepared/data/expanded.pt'
SELECTED = ROOT / '实验/第二步大数据探索-T28-001/prepared/data/selected-private.jsonl'
FULL = ROOT / '实验/还原训练数据-机筛-002/full-train.jsonl'
CASES = ROOT / '实验/整句续练对照-001/cases.jsonl'


def counts(text: str) -> dict:
    return {
        'chars': sum(1 for ch in text if ch.strip()),
        'comma': text.count(',') + text.count('，'),
        'period': text.count('。') + text.count('.'),
        'question': text.count('?') + text.count('？'),
        'exclaim': text.count('!') + text.count('！'),
        'semicolon': text.count(';') + text.count('；'),
    }


def features(text: str, predicted_seconds: float) -> list[float]:
    c = counts(text)
    chars = max(1, c['chars'])
    return [
        math.log1p(chars),
        c['comma'],
        c['period'],
        c['question'],
        c['exclaim'] + c['semicolon'],
        (c['comma'] + c['period'] + c['question'] + c['exclaim'] + c['semicolon']) / chars,
        math.log1p(max(1.0, predicted_seconds)),
        chars / max(1e-6, predicted_seconds),
    ]


FEATURES = ['log1p_chars', 'commas', 'periods', 'questions', 'other_marks', 'mark_rate',
            'log1p_pred_seconds', 'predicted_chars_per_second']


@torch.inference_mode()
def predict_seconds(model, tokens) -> float:
    t = tokens.unsqueeze(0)
    lengths = torch.tensor([len(tokens)])
    _, log_duration, valid = model.encode(t, lengths)
    predicted = torch.expm1(log_duration.clamp(0, math.log1p(CAP))).round().long().clamp_min(1)
    predicted = predicted.masked_fill(~valid, 0)
    return float(predicted.sum().item()) / 50.0


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1.0
    z = (x - mean) / std
    z = np.concatenate([np.ones((len(z), 1)), z], axis=1)
    penalty = np.eye(z.shape[1]) * lam
    penalty[0, 0] = 0.0
    return np.linalg.solve(z.T @ z + penalty, z.T @ y), mean, std


def apply_ridge(model, x: np.ndarray, params) -> np.ndarray:
    w, mean, std = params
    z = (x - mean) / std
    z = np.concatenate([np.ones((len(z), 1)), z], axis=1)
    return z @ w


def main() -> int:
    cache = torch.load(CACHE, map_location='cpu', weights_only=True)
    model, _, _ = load_model(PARENT, CACHE)
    selected = {str(row['id']): row['segment_id'] for row in
                (json.loads(line) for line in SELECTED.read_text().splitlines() if line.strip())}
    full = {row['segment_id']: row for row in
            (json.loads(line) for line in FULL.read_text().splitlines() if line.strip())}

    x_rows, y_rows, skipped = [], [], 0
    for row in cache['rows']:
        segment = selected.get(str(row['id']))
        source = full.get(segment) if segment else None
        if source is None:
            skipped += 1
            continue
        pred_seconds = predict_seconds(model, row['tokens'])
        true_seconds = float(row['durations'].sum().item()) / 50.0
        if pred_seconds <= 0 or true_seconds <= 0:
            skipped += 1
            continue
        x_rows.append(features(source['text'], pred_seconds))
        y_rows.append(math.log(true_seconds / pred_seconds))
    x = np.asarray(x_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    print('rows', len(x), 'skipped', skipped, 'y_mean', float(y.mean()), 'y_std', float(y.std()))

    rng = random.Random(7)
    order = list(range(len(x)))
    rng.shuffle(order)
    cut = int(len(order) * 0.8)
    train, valid = order[:cut], order[cut:]
    best = None
    for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
        params = fit_ridge(x[train], y[train], lam)
        pred = apply_ridge(model, x[valid], params)
        mae = float(np.mean(np.abs(pred - y[valid])))
        if best is None or mae < best[0]:
            best = (mae, lam, params)
    mae, lam, params = best
    print('best_lambda', lam, 'valid_log_ratio_mae', mae)
    pred_all = apply_ridge(model, x, params)
    print('train_log_ratio_mae', float(np.mean(np.abs(pred_all - y))))

    cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
    dev = []
    for case in cases:
        text = case['text']
        # Use the model's actual predicted duration for this text.
        from score_text import prepare_text
        vocab = cache['vocab']
        ids = prepare_text(text, 'short', vocab)[0]
        while isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        pred_seconds = predict_seconds(model, torch.tensor(ids))
        feats = np.asarray([features(text, pred_seconds)], dtype=np.float64)
        scale = float(math.exp(float(apply_ridge(model, feats, params)[0])))
        true_seconds = float(case['duration_s'])
        dev.append({'id': case['segment_id'], 'chars': counts(text)['chars'],
                    'true_s': true_seconds, 'pred_s': round(pred_seconds, 4),
                    'scale': round(scale, 4), 'calibrated_s': round(pred_seconds * scale, 4),
                    'pred_ratio': round(pred_seconds / true_seconds, 4),
                    'calibrated_ratio': round(pred_seconds * scale / true_seconds, 4),
                    'marks': counts(text)})
    result = {
        'rows': len(x), 'skipped': skipped, 'lambda': lam,
        'valid_log_ratio_mae': mae,
        'train_log_ratio_mae': float(np.mean(np.abs(pred_all - y))),
        'y_mean': float(y.mean()), 'y_std': float(y.std()),
        'features': FEATURES,
        'weights': [float(v) for v in params[0]],
        'standardized_weights': [float(v) for v in params[0][1:]],
        'dev': dev,
    }
    out = ROOT / '实验/第二步时长续训-T32-001/duration-calibration.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
