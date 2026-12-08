"""Matched continuation training: Mel L1 only vs Mel L1 + differentiable waveform STFT.

Both arms start from the same Mel-decoder checkpoint (default: update 24,000 of
``实验/还原全量直连-001/model/best.pt``), use the same frozen HuBERT features, the
same batches, the same optimizer, the same schedule and the same number of
updates.  The only difference is the additional multi-resolution STFT loss in
the ``stft`` arm.

Protocol notes
--------------
* batch size defaults to 2 and seed to 0, matching the original full-data run;
* the Mel term is the original masked L1 on valid Mel frames and always has
  effective weight 1.0 in both arms;
* the waveform term decodes the predicted Mel with the frozen Vocos backbone
  and head directly.  ``Vocos.decode`` is intentionally not used because it is
  decorated with ``torch.inference_mode`` and would silently kill the graph;
* the waveform target is the clean 24 kHz waveform.  Only the common valid
  prefix and only STFT frames fully inside that prefix are used, so neither
  padded samples, Vocos reflect padding, nor the last partial hop can leak into
  the loss;
* checkpoints use the project's ``train-mel`` schema and can be loaded by
  ``tts.__main__._load_mel_decoder`` / ``tts.train.load_checkpoint``.

Example
-------
    python train_pair.py \
      --parent-checkpoint /data/wsl/语音信息合成/实验/还原全量直连-001/model/best.pt \
      --encoder-dir /data/wsl/语音信息合成/模型/chinese-hubert-base-fce03754 \
      --train-manifest /data/wsl/语音信息合成/实验/还原训练数据-机筛-002/full-train.jsonl \
      --valid-manifest /data/wsl/语音信息合成/实验/首轮-001/无配乐还原-001/dev.jsonl \
      --output-dir /data/wsl/语音信息合成/实验/整句续练对照-001/run-001 \
      --device cuda --updates 2000 --batch-size 2 --seed 0
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable, Sequence

# The project forbids new downloads.  Keep Hub access offline unless the caller
# explicitly opts in.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from tts.__main__ import _load_mel_decoder
from tts.data import CleanDataset, collate_clean, read_manifest, validate_disjoint_sources
from tts.hubert import load_hubert
from tts.mel import extract_mel_targets, load_vocos, mel_valid_mask
from tts.train import CHECKPOINT_VERSION, MEL, check_encoder, load_checkpoint, select_device


STFT_EPS = 1e-7
ARMS = ("delta",)
ARM_DIRS = {"delta": "delta"}
DELTA_WEIGHT = 1.0
DELTA_LAG = 2


# ---------------------------------------------------------------------------
# Small filesystem / hashing helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _json_line(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, allow_nan=False)


# ---------------------------------------------------------------------------
# Deterministic schedule and batch identity
# ---------------------------------------------------------------------------


def _schedule_factor(update: int, total: int) -> float:
    """The same 5% linear warmup + cosine decay used by ``tts.train``."""
    warmup = max(1, int(total * 0.05))
    if update < warmup:
        return (update + 1) / warmup
    if update >= total:
        return 0.0
    progress = (update - warmup) / (total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


def make_batches(length: int, batch_size: int, updates: int, seed: int) -> list[list[int]]:
    """Build one deterministic, arm-independent list of mini-batches."""
    if length <= 0:
        raise ValueError("Training manifest has no clips")
    if batch_size <= 0 or updates <= 0:
        raise ValueError("batch_size and updates must be positive")

    batches: list[list[int]] = []
    epoch = 0
    while len(batches) < updates:
        generator = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(length, generator=generator).tolist()
        for start in range(0, length, batch_size):
            indices = order[start:start + batch_size]
            if not indices:
                continue
            batches.append(indices)
            if len(batches) == updates:
                break
        epoch += 1
    return batches


def schedule_digest(batches: Sequence[Sequence[int]], batch_size: int, seed: int) -> str:
    payload = json.dumps(
        {"batch_size": batch_size, "seed": seed, "batches": batches},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def batch_digest(batch: dict[str, Tensor]) -> str:
    """Hash the actual padded tensors handed to both arms."""
    digest = hashlib.sha256()
    for name in ("waveforms", "lengths", "mel_waveforms", "mel_waveform_lengths"):
        tensor = batch[name].detach().to("cpu").contiguous()
        digest.update(name.encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def iter_batches(dataset: CleanDataset, batches: Sequence[Sequence[int]]) -> Iterable[dict[str, Tensor]]:
    for indices in batches:
        yield collate_clean([dataset[index] for index in indices])


def validation_batches(length: int, batch_size: int) -> list[list[int]]:
    return [list(range(start, min(start + batch_size, length))) for start in range(0, length, batch_size)]


# ---------------------------------------------------------------------------
# Frozen encoder / frozen differentiable Vocos
# ---------------------------------------------------------------------------


def freeze(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def encode_batch(hub, waveforms: Tensor, lengths: Tensor, device: torch.device) -> tuple[Tensor, Tensor]:
    """Encode each clip alone so padded samples never enter HuBERT attention."""
    features: list[Tensor] = []
    feature_lengths: list[int] = []
    with torch.no_grad():
        for row in range(waveforms.size(0)):
            sample_count = int(lengths[row].item())
            if sample_count <= 0:
                raise ValueError(f"Non-positive waveform length at batch row {row}")
            waveform = waveforms[row, :sample_count].to(device, non_blocking=True)
            result = hub(waveform.unsqueeze(0), torch.tensor([waveform.numel()], device=device))
            if not isinstance(result, (tuple, list)) or len(result) != 2:
                raise RuntimeError("HuBERT forward must return (features, valid_lengths)")
            hidden, valid = result
            hidden = hidden.squeeze(0).to(device, non_blocking=True)
            valid_count = int(valid.reshape(-1)[0].item()) if torch.is_tensor(valid) else int(valid)
            if hidden.ndim != 2:
                raise RuntimeError(f"Expected HuBERT features of shape (frames, dim), got {tuple(hidden.shape)}")
            if not torch.isfinite(hidden).all():
                raise FloatingPointError("HuBERT produced non-finite features")
            if valid_count < 1 or valid_count > hidden.size(0):
                raise RuntimeError(
                    f"HuBERT valid length {valid_count} is outside feature length {hidden.size(0)}"
                )
            features.append(hidden)
            feature_lengths.append(valid_count)

    padded = pad_sequence(features, batch_first=True)
    return padded, torch.tensor(feature_lengths, dtype=torch.long, device=device)


def decode_vocos(vocoder: nn.Module, mel: Tensor, differentiable: bool) -> Tensor:
    """Run Vocos backbone + head, bypassing the inference_mode-decorated decode()."""
    if differentiable:
        # Explicitly enable grad: the training loop must build a graph through
        # the predicted waveform, even though all Vocos parameters are frozen.
        context = torch.enable_grad()
    else:
        context = torch.no_grad()
    with context:
        return vocoder.head(vocoder.backbone(mel.transpose(1, 2).contiguous()))


def predict_mel(
    model: nn.Module,
    features: Tensor,
    lengths: Tensor,
    mel_lengths: Tensor,
    mel_frames: int,
    hub,
) -> Tensor:
    """Call the project decoder, tolerating both the base and HuBERT signatures."""
    kwargs: dict[str, object] = {}
    try:
        parameters = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        parameters = {}

    has_var_keyword = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    if not parameters or "mel_frames" in parameters or has_var_keyword:
        kwargs["mel_frames"] = mel_frames
    if "first_frame_seconds" in parameters or has_var_keyword:
        kwargs["first_frame_seconds"] = hub.first_frame_seconds
    if "frame_step_seconds" in parameters or has_var_keyword:
        kwargs["frame_step_seconds"] = hub.frame_step_seconds
    return model(features, lengths, mel_lengths, **kwargs)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def _stft_magnitude(waveform: Tensor, n_fft: int, hop: int, window: Tensor) -> Tensor:
    spectrum = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    return spectrum.abs()


def multi_resolution_stft_loss(predicted: Tensor, target: Tensor, fft_sizes: Sequence[int]) -> Tensor:
    """Spectral-convergence + log-magnitude L1 on interior frames only."""
    if predicted.shape != target.shape:
        raise ValueError(f"Waveform shapes differ: {tuple(predicted.shape)} vs {tuple(target.shape)}")
    if predicted.ndim != 1:
        raise ValueError("Expected one-dimensional waveforms")
    length = predicted.numel()
    if length < 2:
        raise ValueError("Waveform is too short for STFT loss")

    losses: list[Tensor] = []
    for n_fft in fft_sizes:
        if n_fft > length:
            # Very short clips keep only the resolutions that fit; no padding.
            continue
        hop = n_fft // 4
        if hop <= 0:
            raise ValueError(f"Invalid STFT resolution {n_fft}")
        window = torch.hann_window(n_fft, device=predicted.device, dtype=predicted.dtype)
        predicted_magnitude = _stft_magnitude(predicted, n_fft, hop, window)
        target_magnitude = _stft_magnitude(target.detach(), n_fft, hop, window)

        # center=True creates n_fft//2 reflect-padded samples on each side.
        # A frame t is fully supported by real samples iff
        #   t*hop - n_fft/2 >= 0 and t*hop + n_fft/2 <= length.
        first = (n_fft // 2 + hop - 1) // hop
        last = (length - n_fft // 2) // hop
        last = min(last, predicted_magnitude.size(-1) - 1)
        if last < first:
            raise ValueError(
                f"No fully valid STFT frames for n_fft={n_fft} at waveform length {length}"
            )
        predicted_magnitude = predicted_magnitude[..., first:last + 1]
        target_magnitude = target_magnitude[..., first:last + 1]
        if predicted_magnitude.numel() == 0:
            raise ValueError("Empty STFT slice")

        target_norm = torch.linalg.vector_norm(target_magnitude).clamp_min(1e-8)
        spectral_convergence = torch.linalg.vector_norm(predicted_magnitude - target_magnitude) / target_norm
        log_magnitude = F.l1_loss(
            torch.log(predicted_magnitude + STFT_EPS),
            torch.log(target_magnitude + STFT_EPS),
        )
        term = spectral_convergence + log_magnitude
        if not torch.isfinite(term):
            raise FloatingPointError(f"Non-finite STFT term at n_fft={n_fft}")
        losses.append(term)

    if not losses:
        raise ValueError(f"No STFT resolution fits waveform length {length}")
    return torch.stack(losses).mean()


def compute_loss(
    model: nn.Module,
    batch: dict[str, Tensor],
    arm: str,
    hub,
    extractor: nn.Module,
    vocoder: nn.Module,
    device: torch.device,
    stft_weight: float,
    fft_sizes: Sequence[int],
    *,
    differentiable: bool,
) -> tuple[Tensor, Tensor, Tensor, int, int]:
    """Return (total, mel, stft, mel_frames, stft_samples)."""
    waveforms = batch["waveforms"]
    waveform_lengths = batch["lengths"]
    mel_waveforms = batch["mel_waveforms"]
    mel_waveform_lengths = batch["mel_waveform_lengths"]

    features, feature_lengths = encode_batch(hub, waveforms, waveform_lengths, device)

    # Extract each target before padding, exactly like tts.train's Mel stage.
    targets, mel_lengths = extract_mel_targets(extractor, mel_waveforms, mel_waveform_lengths)
    targets = targets.to(device, non_blocking=True)
    mel_lengths = mel_lengths.to(device)
    mel_frames = targets.size(1)

    prediction = predict_mel(model, features, feature_lengths, mel_lengths, mel_frames, hub)
    if prediction.shape[:2] != targets.shape[:2]:
        raise RuntimeError(
            f"Prediction shape {tuple(prediction.shape)} does not match targets {tuple(targets.shape)}"
        )
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Decoder produced non-finite Mel values")

    valid = mel_valid_mask(mel_lengths, mel_frames)
    if not valid.any():
        raise ValueError("Batch has no valid Mel frames")
    error = F.l1_loss(prediction, targets, reduction="none").mean(dim=-1)
    mel_loss = error.masked_fill(~valid, 0).sum() / valid.sum()
    mel_frames_total = int(mel_lengths.sum().item())

    stft_loss = torch.zeros((), device=device, dtype=mel_loss.dtype)
    stft_samples = 0
    if arm == "delta":
        if mel_frames <= DELTA_LAG:
            raise ValueError(f"Mel frames {mel_frames} <= delta lag {DELTA_LAG}")
        delta_prediction = prediction[:, DELTA_LAG:] - prediction[:, :-DELTA_LAG]
        delta_target = targets[:, DELTA_LAG:] - targets[:, :-DELTA_LAG]
        delta_valid = valid[:, DELTA_LAG:] & valid[:, :-DELTA_LAG]
        if not delta_valid.any():
            raise ValueError("Batch has no valid Mel frame-difference pairs")
        delta_error = F.l1_loss(delta_prediction, delta_target, reduction="none").mean(dim=-1)
        stft_loss = delta_error.masked_fill(~delta_valid, 0).sum() / delta_valid.sum()
        stft_samples = int(delta_valid.sum().item())
    elif arm == "stft":
        terms: list[Tensor] = []
        for row in range(prediction.size(0)):
            predicted_mel_frames = int(mel_lengths[row].item())
            target_samples = int(mel_waveform_lengths[row].item())
            if predicted_mel_frames <= 0 or target_samples <= 0:
                raise ValueError(f"Invalid lengths at batch row {row}")

            # Keep the graph: do not wrap this call in no_grad/inference_mode.
            predicted_waveform = decode_vocos(
                vocoder, prediction[row:row + 1, :predicted_mel_frames], differentiable
            )[0]
            if not torch.isfinite(predicted_waveform).all():
                raise FloatingPointError(f"Non-finite Vocos waveform at batch row {row}")

            # Vocos center-ISTFT drops the final partial hop.  Train only on the
            # common real prefix; never pad the predicted waveform.
            usable = min(predicted_waveform.numel(), target_samples)
            if usable < 2:
                raise ValueError(f"Waveform too short at batch row {row}: {usable} samples")
            target_waveform = mel_waveforms[row, :usable].to(device, non_blocking=True)
            term = multi_resolution_stft_loss(
                predicted_waveform[:usable], target_waveform, fft_sizes
            )
            terms.append(term)
            stft_samples += usable
        stft_loss = torch.stack(terms).mean()

    if arm == "mel":
        total = mel_loss
    elif arm == "stft":
        total = mel_loss + stft_weight * stft_loss
    elif arm == "delta":
        total = mel_loss + DELTA_WEIGHT * stft_loss
    else:
        raise ValueError(f"Unknown arm: {arm}")
    if not torch.isfinite(mel_loss):
        raise FloatingPointError("Non-finite Mel loss")
    if arm in ("stft", "delta") and not torch.isfinite(stft_loss):
        raise FloatingPointError(f"Non-finite {arm} auxiliary loss")
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite total loss")
    return total, mel_loss, stft_loss, mel_frames_total, stft_samples


# ---------------------------------------------------------------------------
# Checkpoint payload
# ---------------------------------------------------------------------------


def rng_state(device: torch.device) -> dict:
    state: dict[str, object] = {"cpu": torch.get_rng_state(), "device": device.type}
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        state["accelerator"] = torch.cuda.get_rng_state(index)
    elif device.type == "mps":
        state["accelerator"] = torch.mps.get_rng_state()
    return state


def checkpoint_payload(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    settings: dict,
    parent_checkpoint: Path,
    parent_sha256: str,
    parent_update: int,
    model_config: dict,
    encoder_id: str,
    update: int,
    best_loss: float,
    arm: str,
    digest: str | None,
    objective: dict,
) -> dict:
    payload = {
        "version": CHECKPOINT_VERSION,
        "stage": MEL,
        "model_config": dict(model_config),
        "encoder_sha256": encoder_id,
        "settings": settings,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": rng_state(device),
        "best_loss": float(best_loss),
        "update": int(update),
        "epoch": 0,
        "next_batch": 0,
        # Extra protocol metadata; ignored by inference loaders.
        "arm": arm,
        "parent_checkpoint": str(parent_checkpoint),
        "parent_sha256": parent_sha256,
        "parent_update": int(parent_update),
        "objective": objective,
        "batch_digest": digest,
    }
    return payload


def check_gradients(model: nn.Module, arm: str, update: int) -> None:
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"Non-finite gradient in {arm} at update {update}: {name}")


# ---------------------------------------------------------------------------
# Validation and training
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(
    *,
    model: nn.Module,
    arm: str,
    dataset: CleanDataset,
    batches: Sequence[Sequence[int]],
    hub,
    extractor: nn.Module,
    vocoder: nn.Module,
    device: torch.device,
    stft_weight: float,
    fft_sizes: Sequence[int],
) -> dict[str, float | int | None]:
    model.eval()
    mel_sum = 0.0
    total_sum = 0.0
    stft_sum = 0.0
    delta_sum = 0.0
    mel_frames = 0
    stft_samples = 0
    delta_pairs = 0
    for batch in iter_batches(dataset, batches):
        total, mel_loss, stft_loss, frames, samples = compute_loss(
            model, batch, arm, hub, extractor, vocoder, device,
            stft_weight, fft_sizes, differentiable=False,
        )
        mel_sum += float(mel_loss.detach()) * frames
        total_sum += float(total.detach()) * frames
        if arm == "stft":
            stft_sum += float(stft_loss.detach()) * samples
        elif arm == "delta":
            delta_sum += float(stft_loss.detach()) * samples
        mel_frames += frames
        stft_samples += samples if arm == "stft" else 0
        delta_pairs += samples if arm == "delta" else 0
    model.train()
    if mel_frames <= 0:
        raise ValueError("Validation produced no Mel frames")
    result: dict[str, float | int | None] = {
        "loss": total_sum / mel_frames,
        "mel_loss": mel_sum / mel_frames,
        "stft_loss": stft_sum / stft_samples if arm == "stft" and stft_samples else None,
        "delta_loss": delta_sum / delta_pairs if arm == "delta" and delta_pairs else None,
        "mel_frames": mel_frames,
        "stft_samples": stft_samples if arm == "stft" else 0,
        "delta_pairs": delta_pairs if arm == "delta" else 0,
    }
    for name, value in result.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise FloatingPointError(f"Non-finite validation metric {name}")
    return result


def run_arm(
    *,
    arm: str,
    output_dir: Path,
    parent_checkpoint: Path,
    parent_sha256: str,
    parent_update: int,
    model_config: dict,
    encoder_id: str,
    settings: dict,
    objective: dict,
    train_dataset: CleanDataset,
    train_batches: Sequence[Sequence[int]],
    valid_dataset: CleanDataset | None,
    valid_batches: Sequence[Sequence[int]],
    hub,
    extractor: nn.Module,
    vocoder: nn.Module,
    device: torch.device,
    args,
) -> tuple[dict, list[str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    model, decoder_encoder_id = _load_mel_decoder(parent_checkpoint, device)
    if decoder_encoder_id != encoder_id:
        raise ValueError(f"{arm}: decoder encoder id changed")
    model.train()

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda update: _schedule_factor(update, args.updates)
    )

    last_path = output_dir / "last.pt"
    best_path = output_dir / "best.pt"
    metrics_path = output_dir / "metrics.jsonl"
    best_loss = math.inf
    best_update: int | None = None
    final_train_loss = math.inf
    final_validation: dict | None = None
    digests: list[str] = []

    stream = metrics_path.open("w", encoding="utf-8")
    try:
        for update, batch in enumerate(iter_batches(train_dataset, train_batches), start=1):
            digest = batch_digest(batch)
            digests.append(digest)
            learning_rate = optimizer.param_groups[0]["lr"]

            optimizer.zero_grad(set_to_none=True)
            total, mel_loss, stft_loss, frames, samples = compute_loss(
                model, batch, arm, hub, extractor, vocoder, device,
                args.stft_weight, args.stft_ffts, differentiable=True,
            )
            loss_value = float(total.detach())
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"{arm}: non-finite total loss before update {update}")
            total.backward()
            check_gradients(model, arm, update)
            optimizer.step()
            scheduler.step()

            final_train_loss = loss_value
            record = {
                "split": "train",
                "arm": arm,
                "update": update,
                "loss": loss_value,
                "mel_loss": float(mel_loss.detach()),
                "stft_loss": float(stft_loss.detach()) if arm == "stft" else None,
                "delta_loss": float(stft_loss.detach()) if arm == "delta" else None,
                "lr": learning_rate,
                "batch_size": int(batch["waveforms"].size(0)),
                "mel_frames": frames,
                "stft_samples": samples if arm == "stft" else 0,
                "delta_pairs": samples if arm == "delta" else 0,
                "batch_digest": digest,
            }
            stream.write(_json_line(record) + "\n")
            stream.flush()
            if update % args.log_every == 0 or update == args.updates:
                print(_json_line(record), flush=True)

            should_evaluate = valid_dataset is not None and (
                update % args.eval_every == 0 or update == args.updates
            )
            if should_evaluate:
                values = evaluate(
                    model=model, arm=arm, dataset=valid_dataset, batches=valid_batches,
                    hub=hub, extractor=extractor, vocoder=vocoder, device=device,
                    stft_weight=args.stft_weight, fft_sizes=args.stft_ffts,
                )
                final_validation = values
                improved = float(values["mel_loss"]) < best_loss
                if improved:
                    best_loss = float(values["mel_loss"])
                    best_update = update
                    atomic_torch_save(
                        best_path,
                        checkpoint_payload(
                            model=model, optimizer=optimizer, scheduler=scheduler, device=device,
                            settings=settings, parent_checkpoint=parent_checkpoint,
                            parent_sha256=parent_sha256, parent_update=parent_update,
                            model_config=model_config, encoder_id=encoder_id,
                            update=update, best_loss=best_loss, arm=arm,
                            digest=digest, objective=objective,
                        ),
                    )
                validation_record = {
                    "split": "validation",
                    "arm": arm,
                    "update": update,
                    **values,
                    "best_checkpoint": improved,
                }
                stream.write(_json_line(validation_record) + "\n")
                stream.flush()
                print(_json_line(validation_record), flush=True)

            if update % args.save_every == 0 or update == args.updates:
                atomic_torch_save(
                    last_path,
                    checkpoint_payload(
                        model=model, optimizer=optimizer, scheduler=scheduler, device=device,
                        settings=settings, parent_checkpoint=parent_checkpoint,
                        parent_sha256=parent_sha256, parent_update=parent_update,
                        model_config=model_config, encoder_id=encoder_id,
                        update=update, best_loss=best_loss if math.isfinite(best_loss) else final_train_loss,
                        arm=arm, digest=digest, objective=objective,
                    ),
                )
                atomic_torch_save(
                    output_dir / f"checkpoint-{update:05d}.pt",
                    checkpoint_payload(
                        model=model, optimizer=optimizer, scheduler=scheduler, device=device,
                        settings=settings, parent_checkpoint=parent_checkpoint,
                        parent_sha256=parent_sha256, parent_update=parent_update,
                        model_config=model_config, encoder_id=encoder_id,
                        update=update, best_loss=best_loss if math.isfinite(best_loss) else final_train_loss,
                        arm=arm, digest=digest, objective=objective,
                    ),
                )
    finally:
        stream.close()

    if not last_path.is_file():
        raise RuntimeError(f"{arm}: training ended without a last.pt")
    if not best_path.is_file():
        # No validation manifest was supplied: the final state is the best
        # available checkpoint.  It still has the standard train-mel schema.
        atomic_copy(last_path, best_path)
        best_update = args.updates
        best_loss = final_train_loss

    return (
        {
            "arm": arm,
            "directory": str(output_dir),
            "updates": args.updates,
            "final_train_loss": final_train_loss,
            "final_validation": final_validation,
            "best_loss": best_loss if math.isfinite(best_loss) else None,
            "best_update": best_update,
            "last_checkpoint": str(last_path),
            "last_sha256": sha256_file(last_path),
            "best_checkpoint": str(best_path),
            "best_sha256": sha256_file(best_path),
        },
        digests,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def _nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Matched Mel-only vs Mel+differentiable waveform STFT continuation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--parent-checkpoint", required=True, type=Path,
                        help="train-mel checkpoint to continue from (expected update 24000)")
    parser.add_argument("--parent-update", type=_nonnegative_int, default=24000,
                        help="expected update stored in the parent checkpoint; 0 disables the check")
    parser.add_argument("--allow-parent-update-mismatch", action="store_true")
    parser.add_argument("--expect-parent-sha256", default=None,
                        help="optional expected SHA-256 of the parent checkpoint file")
    parser.add_argument("--encoder-dir", required=True, type=Path,
                        help="fixed Chinese HuBERT directory")
    parser.add_argument("--expect-encoder-sha256", default=None,
                        help="optional expected HuBERT content_id")
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--valid-manifest", type=Path, default=None,
                        help="optional development manifest for validation/best.pt")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--updates", type=_positive_int, default=2000)
    parser.add_argument("--batch-size", type=_positive_int, default=2)
    parser.add_argument("--seed", type=_nonnegative_int, default=0)
    parser.add_argument("--lr", type=_positive_float, default=0.0002)
    parser.add_argument("--weight-decay", type=_nonnegative_float, default=0.01)
    parser.add_argument("--stft-weight", type=_nonnegative_float, default=0.1,
                        help="weight of the multi-resolution waveform STFT term")
    parser.add_argument("--stft-ffts", type=_positive_int, nargs="+", default=[512, 1024, 2048],
                        help="STFT FFT sizes; hop is n_fft//4")
    parser.add_argument("--eval-every", type=_positive_int, default=500)
    parser.add_argument("--save-every", type=_positive_int, default=500)
    parser.add_argument("--log-every", type=_positive_int, default=10)
    parser.add_argument("--overwrite", action="store_true",
                        help="allow writing into an output directory that already has summary.json")
    parser.add_argument("--allow-downloads", action="store_true",
                        help="do not force Hugging Face offline mode (default: offline)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    started = time.time()
    args = parse_args(argv)

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if args.allow_downloads:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)

    args.parent_checkpoint = args.parent_checkpoint.expanduser().resolve()
    args.encoder_dir = args.encoder_dir.expanduser().resolve()
    args.train_manifest = args.train_manifest.expanduser().resolve()
    if args.valid_manifest is not None:
        args.valid_manifest = args.valid_manifest.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()

    fft_sizes = sorted(set(args.stft_ffts))
    if not fft_sizes or any(value < 64 or value % 4 for value in fft_sizes):
        raise ValueError("Each STFT FFT size must be an integer >= 64 divisible by 4")
    args.stft_ffts = fft_sizes

    markers = (
        args.output_dir / "summary.json",
        args.output_dir / ARM_DIRS["delta"] / "last.pt",
    )
    if any(path.exists() for path in markers) and not args.overwrite:
        raise FileExistsError(
            f"{args.output_dir} already contains another pair run; pass --overwrite to reuse it"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_clips = read_manifest(args.train_manifest)
    valid_clips = read_manifest(args.valid_manifest) if args.valid_manifest is not None else None
    if valid_clips is not None:
        validate_disjoint_sources(train_clips, valid_clips)

    train_sha = sha256_file(args.train_manifest)
    valid_sha = sha256_file(args.valid_manifest) if args.valid_manifest is not None else None
    parent_sha = sha256_file(args.parent_checkpoint)
    if args.expect_parent_sha256 is not None and parent_sha != args.expect_parent_sha256:
        raise ValueError(
            f"Parent checkpoint SHA-256 is {parent_sha}, expected {args.expect_parent_sha256}"
        )

    device = select_device(args.device)
    torch.manual_seed(args.seed)

    parent = load_checkpoint(args.parent_checkpoint, MEL)
    parent_update = int(parent["update"])
    if args.parent_update and parent_update != args.parent_update and not args.allow_parent_update_mismatch:
        raise ValueError(
            f"Parent checkpoint is update {parent_update}, expected {args.parent_update}; "
            "pass --allow-parent-update-mismatch to override"
        )
    model_config = dict(parent["model_config"])

    probe_model, decoder_encoder_id = _load_mel_decoder(args.parent_checkpoint, device)
    check_encoder(parent, decoder_encoder_id)
    del probe_model

    hub = load_hubert(args.encoder_dir, device)
    if isinstance(hub, nn.Module):
        freeze(hub)
    else:
        if hasattr(hub, "eval"):
            hub.eval()
        if hasattr(hub, "parameters"):
            for parameter in hub.parameters():
                parameter.requires_grad_(False)

    encoder_id = str(hub.content_id)
    check_encoder({"encoder_sha256": decoder_encoder_id}, encoder_id)
    if args.expect_encoder_sha256 is not None and encoder_id != args.expect_encoder_sha256:
        raise ValueError(f"Encoder content_id is {encoder_id}, expected {args.expect_encoder_sha256}")

    # Shared frozen Vocos.  Only backbone/head move to the accelerator; the
    # feature extractor stays on CPU so Mel targets are extracted exactly as in
    # the original training path.
    vocoder = load_vocos()
    extractor = freeze(vocoder.feature_extractor.cpu())
    freeze(vocoder.backbone.to(device))
    freeze(vocoder.head.to(device))

    train_dataset = CleanDataset(train_clips)
    valid_dataset = CleanDataset(valid_clips) if valid_clips is not None else None
    train_batches = make_batches(len(train_dataset), args.batch_size, args.updates, args.seed)
    digest_schedule = schedule_digest(train_batches, args.batch_size, args.seed)
    valid_batches = (
        validation_batches(len(valid_dataset), args.batch_size) if valid_dataset is not None else []
    )

    settings = {
        "updates": args.updates,
        "batch_size": args.batch_size,
        "accumulate": 1,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "manifest_sha256": [train_sha] + ([valid_sha] if valid_sha is not None else []),
    }
    objective = {
        "mel": "masked L1 over valid Mel frames; weight 1.0 in both arms",
        "waveform": "multi-resolution STFT spectral convergence + log-magnitude L1",
        "stft_weight": args.stft_weight,
        "delta": "masked L1 over adjacent Mel frame differences (lag 2); weight 1.0 in the delta arm",
        "delta_weight": DELTA_WEIGHT,
        "delta_lag_frames": DELTA_LAG,
        "stft_ffts": list(args.stft_ffts),
        "stft_hop": "n_fft // 4",
        "waveform_target": "clean 24 kHz waveform; common real prefix only",
        "vocoder": "frozen charactr/vocos-mel-24khz backbone+head; decode() not used",
        "padding": "per-clip HuBERT encoding; padding masked in Mel; no padded/edge STFT frames",
        "best_selection": "validation Mel L1 (same criterion in both arms)",
    }
    protocol = {
        "command": " ".join([str(Path(__file__).name), *raw_argv]),
        "parent": {
            "path": str(args.parent_checkpoint),
            "sha256": parent_sha,
            "update": parent_update,
            "stage": parent["stage"],
            "version": parent["version"],
            "encoder_sha256": parent["encoder_sha256"],
            "model_config": model_config,
        },
        "encoder": {"directory": str(args.encoder_dir), "content_id": encoder_id},
        "manifests": {
            "train": {"path": str(args.train_manifest), "sha256": train_sha, "clips": len(train_clips)},
            "valid": (
                {"path": str(args.valid_manifest), "sha256": valid_sha, "clips": len(valid_clips)}
                if valid_clips is not None else None
            ),
        },
        "recipe": settings,
        "schedule": {
            "warmup_fraction": 0.05,
            "decay": "cosine",
            "effective_batch_size": args.batch_size,
        },
        "objective": objective,
        "batch_schedule": {
            "sha256": digest_schedule,
            "updates": args.updates,
            "batch_size": args.batch_size,
            "seed": args.seed,
        },
        "device": str(device),
        "torch_version": torch.__version__,
    }
    atomic_json(args.output_dir / "protocol.json", protocol)

    results: dict[str, dict] = {}
    arm_digests: dict[str, list[str]] = {}
    for arm in ARMS:
        print(f"=== arm {arm} ===", flush=True)
        result, digests = run_arm(
            arm=arm,
            output_dir=args.output_dir / ARM_DIRS[arm],
            parent_checkpoint=args.parent_checkpoint,
            parent_sha256=parent_sha,
            parent_update=parent_update,
            model_config=model_config,
            encoder_id=encoder_id,
            settings=settings,
            objective=objective,
            train_dataset=train_dataset,
            train_batches=train_batches,
            valid_dataset=valid_dataset,
            valid_batches=valid_batches,
            hub=hub,
            extractor=extractor,
            vocoder=vocoder,
            device=device,
            args=args,
        )
        results[arm] = result
        arm_digests[arm] = digests

    if len(arm_digests["delta"]) != args.updates:
        raise RuntimeError("Delta arm did not record the expected number of batches")

    atomic_json(
        args.output_dir / "batch_digests.json",
        {
            "schedule_sha256": digest_schedule,
            "updates": args.updates,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "digests": [
                {"update": update, "sha256": digest}
                for update, digest in enumerate(arm_digests["delta"], start=1)
            ],
        },
    )

    summary = {
        "status": "completed",
        "protocol": protocol,
        "arms": results,
        "batch_digests": {
            "schedule_sha256": digest_schedule,
            "count": len(arm_digests["delta"]),
            "first": arm_digests["delta"][0] if arm_digests["delta"] else None,
            "last": arm_digests["delta"][-1] if arm_digests["delta"] else None,
            "single_arm": True,
        },
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps({"status": "completed", "output_dir": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
