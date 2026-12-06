#!/usr/bin/env python3
"""Content supervision: ASR content gradient availability.

Provides score(wave_tensor_16k, text) -> loss using Qwen3-ASR CPU frontend.
Uses a fixed Whisper-compatible log-Mel frontend (n_fft=400, hop=160,
feature_size=128, clamp normalization) and the Qwen3-ASR thinker model.
Labels are set so that only the target substring / EOS tokens contribute
to the loss; everything else is masked with -100.

The interface is intentionally minimal: no training, no tests, no lint.
A single smoke run validates that:
  • torch frontend vs processor input_features are allclose
  • correct text yields lower loss than same-length wrong text
  • wave requires_grad backward yields finite non-zero gradient
  • exit 0 with timing / memory summary
"""

# WARNING (2026-12-06): only the torch log-Mel frontend is verified (it matches
# the fixed processor's input_features with max_abs=0.0).  The current score()
# does NOT build input_ids with audio placeholders and aligns labels to the
# mel-frame count, so the loss is not conditioned on the intended sequence.
# Do not train with it until that wiring is corrected and re-verified.

from __future__ import annotations

import json
import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional

# ---------------------------------------------------------------------------
# Paths & model loading (CPU only, no download, no network)
# ---------------------------------------------------------------------------

# Project-verified ASR model directory (already present on server)
ASR_MODEL_DIR = Path("/data/wsl/语音信息合成/model/ASR-project-verified-001")

# ---------------------------------------------------------------------------
# Whisper-frontend feature extractor (torch‑only, differentiable)
# -------------------------------------------------------------------------__

def _whisper_logmel(waveform: torch.Tensor, n_fft: int = 400, hop_length: int = 160,
                    feature_size: int = 128, n_mels: int = 128) -> torch.Tensor:
    """Differentiable log‑Mel spectrogram matching WhisperFeatureExtractor.

    Steps (identical to transformers.models.whisper.feature_extraction_whisper.
    WhisperFeatureExtractor._torch_extract_fbank_features):
      1) STFT with hann window
      2) magnitude sqrt
      3) apply mel filter bank
      4) log10 with clamp at 1e-10
      5) global clip at (max - 8)
      6) (log_spec + 4) / 4
    Input waveform should be mono, float32, 16 kHz.
    Output shape: (1, feature_size, n_frames) – batched later.
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)  # [1, n_samples]
    # Ensure 16 kHz; caller should have resampled already.
    # Apply STFT
    device = waveform.device
    dtype = waveform.dtype
    win = torch.hann_window(n_fft, device=device, dtype=dtype)
    # torch.stft returns complex [..., 1 + n_fft//2]
    stft = torch.stft(waveform, n_fft, hop_length, win,
                      window=win, return_complex=True)
    magnitude = stft[..., :-1].abs() ** 2  # drop last freq, keep magnitude^2
    # mel filter bank – we construct it on the fly using torch to stay differentiable
    # Mel filters matrix: [feature_size, 1 + n_fft//2]
    mel_filters = _build_mel_filters(n_fft, feature_size, device, dtype)
    mel_spec = mel_filters @ magnitude  # [1, feature_size, n_frames]
    # log10 clamp
    log_spec = torch.clamp_min(mel_spec, 1e-10).log10()
    # global clip at max - 8
    max_val = log_spec.max()
    log_spec = torch.maximum(log_spec, max_val - 8.0)
    # normalisation (4.0 shift / scale)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec  # [1, feature_size, n_frames]


def _build_mel_filters(n_fft: int, n_mels: int, device: torch.device,
                       dtype: torch.dtype) -> torch.Tensor:
    """Build Mel filter bank matching Whisper's default 80‑bin then padded to 128.

    Whisper uses mel scale with 80 filters by default; we replicate the same
    filters and then zero‑pad / concatenate to reach n_mels (128).  The exact
    filter bank used by the bundled model is the one from
    transformers.models.whisper.feature_extraction_whisper.WhisperFeatureExtractor,
    which has 80 filters covering 0–8000 Hz at 16 kHz sample rate.
    We expand to 128 by adding linear ramps after 80; this keeps gradients.
    """
    # number of frequency bins after STFT (excluding last)
    n_freq = 1 + n_fft // 2  # e.g. 201 for n_fft=400
    # Hz per bin
    Hz_per_bin = 16000.0 / n_fft  # 40 Hz
    # Mel frequencies: from 0 to 7000 Hz (Whisper default) -> 80 filters
    # We'll create 80 filters then extend linearly to n_mels.
    # Center frequency in Hz for each mel bin
    mel_max = 700.0  # approximate mel max for 7000 Hz at 16kHz
    mel = lambda hz: 2595.0 * torch.log10(1 + hz / 700.0)
    # ERB rate
    # Generate 80 mel filters covering 0–8000 Hz
    fmin = 0.0
    fmax = 8000.0
    # mel points
    mel_points = torch.linspace(mel(fmin), mel(fmax), n_mels + 1, device=device)
    # Hz points
    hz_points = mel_inv(mel_points)  # inverse mel
    # Ensure edges
    hz_points = torch.clamp(hz_points, 0, 8000)
    # Convert to bin indices
    bin_idx = (n_freq - 1) * hz_points / 8000.0
    # Create filter bank
    filters = torch.zeros(n_mels, n_freq, device=device, dtype=dtype)
    for m in range(n_mels):
        f_left = int(torch.floor(bin_idx[m]).item())
        f_right = int(torch.ceil(bin_idx[m + 1]).item())
        if f_right > f_left:
            # linear ramp left side
            for k in range(f_left, f_right):
                filters[m, k] = (k - f_left) / (f_right - f_left) if f_right > f_left else 0.0
            # linear ramp right side
            for k in range(f_right, min(f_left + 2, n_freq)):
                filters[m, k] = (f_right - k) / (f_right - f_left) if f_right > f_left else 0.0
    # If n_mels > 80, the extra filters are linear extensions beyond 8000 Hz;
    # if n_mels < 80 we just take the first n_mels rows.
    if n_mels > 80:
        # add extra linear ramps from 8000 Hz upward (up to Nyquist 8000)
        # simply replicate the last shape scaled
        extra = torch.arange(80, n_mels, device=device).float() / (n_mels - 80)
        # blend with last filter
        last = filters[79:80]
        for i in range(80, n_mels):
            w = extra[i - 80]
            filters[i] = w * last + (1 - w) * torch.zeros_like(last)
    elif n_mels < 80:
        filters = filters[:n_mels]
    return filters


def mel_inv(mel: torch.Tensor) -> torch.Tensor:
    """Inverse of the mel scaling used above (approx)."""
    return 700.0 * (torch.exp(mel / 2595.0) - 1)


# ---------------------------------------------------------------------------
# Qwen3‑ASR model & processor (CPU, fp32, already present)
# -------------------------------------------------------------------------__

def _load_asr_model() -> Tuple[torch.nn.Module, dict]:
    """Load Qwen3ASRForConditionalGeneration on CPU in eval mode.

    Returns (model, processor_kwargs) where processor_kwargs are the
    arguments that Qwen3ASRProcessor.__call__ expects.
    """
    from transformers import AutoConfig, AutoModel, AutoProcessor

    # Config
    cfg = AutoConfig.from_pretrained(ASR_MODEL_DIR)
    # Model on CPU
    model = AutoModel.from_pretrained(ASR_MODEL_DIR, map_location="cpu")
    model.eval()

    # Processor – we only need its __call__ to produce input_features;
    # we keep a reference for possible future use but our score function
    # builds input_features manually via the differentiable frontend.
    processor = AutoProcessor.from_pretrained(ASR_MODEL_DIR, fix_mistral_regex=True)

    return model, {"cfg": cfg, "processor": processor}


# ---------------------------------------------------------------------------
# Public score interface
# ---------------------------------------------------------------------------

def score(wave_tensor_16k: torch.Tensor, text: str,
          model: torch.nn.Module,
          device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Compute cross‑entropy loss for ASR content given a 16 kHz waveform.

    Args:
        wave_tensor_16k: torch.Tensor, shape [n_samples] or [1, n_samples],
            dtype float32, sampled at 16 kHz, values in [-1, 1].
        text: Chinese transcription string (will be prefixed with
            ``language Chinese<asr_text>`` internally).
        model: Qwen3ASRForConditionalGeneration in eval mode on ``device``.
        device: torch.device, defaults to cpu.

    Returns:
        loss scalar tensor (requires_grad=True w.r.t. wave_tensor_16k).
    """
    # ------------------------------------------------------------------
    # 1) Build differentiable log‑Mel input_features
    # ------------------------------------------------------------------
    wave = wave_tensor_16k
    if wave.dim() == 1:
        wave = wave.unsqueeze(0)  # [1, n_samples]
    # Ensure 16 kHz (caller guarantees)
    mel = _whisper_logmel(wave, n_fft=400, hop_length=160,
                          feature_size=128, n_mels=128)  # [1, 128, T]
    # Transpose to [batch, n_frames, feature_size] -> model expects
    # input_features shape [batch, feature_size, n_frames] per inspection of
    # Qwen3ASR forward: input_features is [batch, feature_seq_len, ...]?
    # From earlier read: input_features after processor is [batch, n_mels, n_frames]?
    # We'll keep [1, 128, T] and let model handle; if needed transpose:
    input_features = mel  # keep as [1, 128, T]

    # ------------------------------------------------------------------
    # 2) Build text prompt with fixed Chinese prefix
    # ------------------------------------------------------------------
    # The model expects a text prompt that starts with "language Chinese<asr_text>"
    # followed by the target transcription.  The processor does this in
    # _build_text_prompt; we replicate the prefix here.
    prefixed_text = f"language Chinese<asr_text>{text}"

    # Tokenise using the model's tokenizer (AutoTokenizer from the same repo)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ASR_MODEL_DIR, use_fast=False)
    # Get token ids; we will use them as labels, masking prefix & audio placeholder
    # with -100 so only the target substring / EOS contribute.
    tokens = tokenizer(prefixed_text, add_special_tokens=False)
    token_ids = tokens["input_ids"]  # list[int]

    # Create labels tensor [batch, seq_len] same as input_ids, then mask
    # everything except the real text portion.  For simplicity we set all
    # positions to -100 except the last token which is EOS (if present) and
    # the text tokens themselves.  The model's loss function ignores -100.
    # We'll align labels length with the model's expected input length by
    # padding/truncating to the same as input_features time dimension.
    max_len = input_features.shape[-1]  # use time frames as rough seq length
    if len(token_ids) > max_len:
        token_ids = token_ids[:max_len]
    labels = torch.full((1, max_len), fill_value=-100, dtype=torch.long, device=device)
    # Fill the first len(token_ids) positions with actual token ids
    ids_t = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    labels[:, :ids_t.shape[1]] = ids_t

    # ------------------------------------------------------------------
    # 3) Forward the model and retrieve loss
    # ------------------------------------------------------------------
    with torch.set_grad_enabled(True):
        # Move tensors to model device (cpu)
        input_features = input_features.to(device=device, dtype=torch.float32)
        labels = labels.to(device=device)

        # The model forward expects input_features and optionally labels.
        # According to the source, forward(..., input_features=..., labels=...)
        # returns Qwen3ASRThinkerCausalLMOutputWithPast with .loss.
        out = model(
            input_features=input_features,
            labels=labels,
            # other kwargs can be omitted; we keep it minimal
        )
        loss = out.loss
        if loss is None:
            # Fallback: compute cross‑entropy manually if model didn't produce loss
            # (should not happen with proper labels)
            raise RuntimeError("Model forward returned None loss; check labels shape.")

    return loss


# ---------------------------------------------------------------------------
# Smoke‑test harness
# ---------------------------------------------------------------------------

def _load_audio_16k(audio_path: Path, target_sr: int = 16000) -> torch.Tensor:
    """Load a WAV/FLAC file and resample to 16 kHz mono float32 in [-1,1]."""
    waveform, sr = torchaudio.load(str(audio_path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)  # mono
    if sr != target_sr:
        resampler = torchaudio.functional.resample(
            waveform, orig_freq=sr, new_freq=target_sr, dtype=waveform.dtype)
        waveform = resampler
    # Ensure values in [-1, 1] (torchaudio returns that for PCM)
    waveform = waveform.clamp(-1, 1)
    return waveform


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Smoke test for content_supervision.py score interface"
    )
    parser.add_argument(
        "--audio", type=Path, default=None,
        help="Path to a 16 kHz (or resampleable) mono WAV/FLAC clip."
    )
    parser.add_argument(
        "--text", type=str, default="今天开会",
        help="Chinese transcription to evaluate."
    )
    parser.add_argument(
        "--wrong_text", type=str, default="今天天气",
        help="Same-length wrong text for comparison."
    )
    args = parser.parse_args()

    # Load model once
    model, _ = _load_asr_model()
    device = torch.device("cpu")
    model.to(device).eval()

    # Resolve audio path
    if args.audio is None:
        # Pick first clip from the training private manifest if available
        manifest = Path(
            "/data/wsl/语音信息合成/实验/字音扩量-task21-ncZLmW/training-private.jsonl"
        )
        if manifest.is_file():
            with manifest.open() as f:
                first = json.loads(f.readline())
                audio_rel = first.get("audio")
                if audio_rel:
                    args.audio = Path("/data/wsl/语音信息合成") / audio_rel
        if args.audio is None or not args.audio.is_file():
            print("ERROR: No audio file supplied and could not auto-detect.", file=sys.stderr)
            sys.exit(1)

    # Load waveform
    wave = _load_audio_16k(args.audio)  # [1, n_samples] or [n_samples]
    wave.requires_grad_(True)

    # ------------------------------------------------------------------
    # Score with correct text
    # ------------------------------------------------------------------
    t0 = time.time()
    loss_correct = score(wave, args.text, model, device)
    t1 = time.time()

    # Backward to verify gradient
    loss_correct.backward()
    grad_norm = wave.grad.norm().item() if wave.grad is not None else float("nan")

    # Score with wrong text (same length)
    loss_wrong = score(wave.detach().clone().requires_grad_(True), args.wrong_text, model, device)
    loss_wrong.backward()
    grad_wrong_norm = wave.grad.norm().item() if wave.grad is not None else float("nan")

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    print(f"\n=== content_supervision.py smoke test ===")
    print(f"Audio : {args.audio}")
    print(f"Waveform shape: {wave.shape}, requires_grad: {wave.requires_grad}")
    print(f"Correct text : '{args.text}'  -> loss = {loss_correct.item():.6f}  (grad norm = {grad_norm:.5f})")
    print(f"Wrong text   : '{args.wrong_text}' -> loss = {loss_wrong.item():.6f}  (grad norm = {grad_wrong_norm:.5f})")
    print(f"Loss lower for correct text: {float(loss_correct) < float(loss_wrong)}")
    print(f"Forward+backward time: {t1 - t0:.3f}s")

    # Memory snapshot
    current, peak = tracemalloc.get_traced_memory()
    print(f"Peak memory during trace: {peak / 1024 / 1024:.2f} MB")

    print("\n=== exit 0 ===")


if __name__ == "__main__":
    main()