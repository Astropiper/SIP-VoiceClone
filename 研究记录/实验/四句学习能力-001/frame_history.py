"""Frame-history residual decoder around the isolated monotonic text model.

This module wraps an existing ``base`` model (the ``monotonic.Model`` returned
by ``run_trial.model_for('new', ...)``) without editing that module.  It keeps
``base.encode``, ``base.duration`` and ``base.center`` / ``base.scale`` intact
and reuses the base prototype on every frame.  The legacy residual path
(``base.expand``, ``base.blocks``, ``base.norms``, ``base.output``) stays in the
state dict for reload compatibility but is frozen and never called; only the
new history decoder is optimized.

For every frame the decoder receives the same text context and relative phase
that ``base.render_frames`` computes, concatenated with the previous
normalized target frame.  Teacher mode is vectorized and shifts the target by
one frame, so frame *t* can only see target *t-1* (frame 0 sees zeros).  Free
mode (``generate``, or ``render_frames`` without a target) runs the identical
decoder one frame at a time and feeds back its own previous prediction.
Frame counts are fixed in both modes: supplied by the caller in
``render_frames``, or predicted once by ``base.duration`` in ``generate``.

New parameters: ``input`` projects [text context, r, sin(pi r), cos(pi r),
previous frame] to 128 channels; ``history`` is a single-layer 128-unit GRU;
``output`` maps 128 back to a 768-dimensional residual.  ``output`` is
zero-initialized, so an untrained wrapper reproduces the base prototype.
No extra context rank or alignment mechanism is introduced.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


_GRU_DIM = 128
_GRU_LAYERS = 1
_PHASE_DIM = 3
_LEGACY_PARTS = ("expand", "blocks", "norms", "output")
_PAUSE_TOKENS = frozenset(",.!?;:'-") | {"<space>"}


def _mask(lengths, size):
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


def _pause(token):
    # Same token test as train_pair_study.pause, kept local to avoid a
    # cross-directory import from the training script.
    return token in _PAUSE_TOKENS


class FrameHistory(nn.Module):
    """Wrap ``base`` with a one-layer GRU decoder over previous frames.

    The wrapper exposes ``encode``, ``duration``, ``center`` and ``scale`` as
    the base objects, so existing drivers that read those attributes keep
    working.  All base parameters remain in ``state_dict`` under the ``base.``
    prefix; a checkpoint saved from this wrapper reloads strictly into a fresh
    ``FrameHistory(base)`` built from the same parent.
    """

    def __init__(self, base):
        super().__init__()
        self.base = base
        config = getattr(base, "config", None)
        text_dim = getattr(config, "dimension", None)
        if text_dim is None:
            text_dim = base.embedding.weight.size(1)
        acoustic_dim = getattr(config, "acoustic_dim", None)
        if acoustic_dim is None:
            acoustic_dim = getattr(base.output, "out_features", 768)
        self.text_dim = int(text_dim)
        self.acoustic_dim = int(acoustic_dim)
        self.gru_dim = _GRU_DIM

        self.input = nn.Linear(self.text_dim + _PHASE_DIM + self.acoustic_dim, self.gru_dim)
        self.history = nn.GRU(self.gru_dim, self.gru_dim, num_layers=_GRU_LAYERS, batch_first=True)
        self.output = nn.Linear(self.gru_dim, self.acoustic_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

        for name in _LEGACY_PARTS:
            legacy = getattr(base, name, None)
            if legacy is not None:
                legacy.requires_grad_(False)

    @property
    def center(self):
        return self.base.center

    @property
    def scale(self):
        return self.base.scale

    @property
    def duration(self):
        return self.base.duration

    def encode(self, tokens, lengths):
        """Delegate to ``base.encode``; its parameters stay trainable."""
        return self.base.encode(tokens, lengths)

    @staticmethod
    def _positions(durations, limit):
        lengths = durations.sum(1).clamp(max=limit)
        size = int(lengths.max())
        if size <= 0:
            raise ValueError("No frames to render")
        ends = durations.cumsum(1).contiguous()
        frames = torch.arange(size, device=durations.device).expand(durations.size(0), -1).contiguous()
        pos = torch.searchsorted(ends, frames, right=True).clamp(max=durations.size(1) - 1)
        count = durations.gather(1, pos).clamp_min(1)
        phase = (frames - ends.gather(1, pos) + count + 0.5) / count
        return pos, phase, lengths

    def _features(self, h, pos, phase):
        context = h.gather(1, pos.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        cyclic = torch.stack((phase, torch.sin(math.pi * phase), torch.cos(math.pi * phase)), dim=-1)
        return torch.cat((context, cyclic.to(context.dtype)), dim=-1)

    def _teacher(self, h, proto, durations, limit, target):
        pos, phase, lengths = self._positions(durations, limit)
        size = int(lengths.max())
        if (target.ndim != 3 or target.size(0) != h.size(0) or target.size(2) != proto.size(-1)
                or target.size(1) < size):
            raise ValueError("Teacher target must be normalized frames covering the rendered length")
        valid = _mask(lengths, size)
        start = target.new_zeros(h.size(0), 1, self.acoustic_dim)
        previous = torch.cat((start, target[:, :size - 1]), dim=1) if size > 1 else start
        x = torch.cat((self._features(h, pos, phase), previous), dim=-1)
        sequence, _ = self.history(torch.tanh(self.input(x)))
        own = proto.gather(1, pos.unsqueeze(-1).expand(-1, -1, proto.size(-1)))
        frame = own + self.output(sequence)
        return frame.masked_fill(~valid.unsqueeze(-1), 0), lengths

    def _free(self, h, proto, durations, limit):
        pos, phase, lengths = self._positions(durations, limit)
        size = int(lengths.max())
        valid = _mask(lengths, size)
        previous = h.new_zeros(h.size(0), self.acoustic_dim)
        state = None
        frames = []
        for t in range(size):
            x = torch.cat(
                (self._features(h, pos[:, t:t + 1], phase[:, t:t + 1]).squeeze(1), previous), dim=-1
            )
            sequence, state = self.history(torch.tanh(self.input(x)).unsqueeze(1), state)
            own = proto.gather(1, pos[:, t:t + 1].unsqueeze(-1).expand(-1, -1, proto.size(-1))).squeeze(1)
            frame = own + self.output(sequence[:, 0])
            previous = torch.where(valid[:, t].unsqueeze(-1), frame, previous)
            frames.append(frame)
        return torch.stack(frames, dim=1).masked_fill(~valid.unsqueeze(-1), 0), lengths

    def render_frames(self, h, proto, durations, limit, target=None):
        """Render normalized frames at fixed ``durations``.

        ``target`` (normalized frames) selects vectorized teacher forcing: the
        frame input at index *t* is ``target[:, t-1]``, with zeros at *t=0*, so
        the current target is never exposed.  With ``target=None`` the same
        decoder runs stepwise in free mode and feeds back its own previous
        prediction.  Both paths return ``(frames, lengths)`` in normalized
        space and mask padded frames to zero; neither replaces fixed counts
        with predicted ones.
        """
        if target is None:
            return self._free(h, proto, durations, limit)
        return self._teacher(h, proto, durations, limit, target)

    @torch.inference_mode()
    def generate(self, tokens, tl, cap):
        """Text-only generation: predicted durations, then free-frame AR."""
        h, proto, log_duration = self.encode(tokens, tl)
        durations = torch.expm1(log_duration.clamp(max=math.log1p(cap + 1))).round().long().clamp_min(1)
        durations = durations.masked_fill(~_mask(tl, tokens.shape[1]), 0)
        frames, lengths = self.render_frames(h, proto, durations, cap)
        return frames * self.scale + self.center, lengths, durations.sum(1) >= cap, durations


def loss_for(model, params, ids, alloc, vocab, delta=True):
    """Matched training loss for ``FrameHistory``.

    Signature and returned parts mirror ``train_pair_study.loss_for``:
    ``(loss, parts, change)``.  Fixed allocations are teacher-forced; the loss
    keeps frame L1, prototype matching at 0.2, duration smooth-L1 at 0.5 and
    the optional within-spoken signed-delta term.  ``prediction`` is the frame
    L1 value; discrete-center classification is outside this wrapper.
    """
    if not isinstance(model, FrameHistory):
        raise TypeError("History loss requires a FrameHistory model")
    tokens, tl, feat, fl = params
    target = (feat - model.center) / model.scale
    h, proto, log_duration = model.encode(tokens, tl)
    dur = torch.zeros_like(tokens)
    for i, j in enumerate(ids):
        dur[i, :len(alloc[j])] = torch.tensor(alloc[j], device=dur.device)
    pred, length = model.render_frames(h, proto, dur, feat.shape[1], target=target)
    if not torch.equal(length, fl):
        raise ValueError("Rendered frame lengths do not match the target")

    fm = torch.arange(feat.shape[1], device=tokens.device)[None, :] < fl[:, None]
    tm = torch.arange(tokens.shape[1], device=tokens.device)[None, :] < tl[:, None]
    ends = dur.cumsum(1).contiguous()
    fr = torch.arange(feat.shape[1], device=tokens.device).expand(dur.size(0), -1).contiguous()
    own_ids = torch.searchsorted(ends, fr, right=True).clamp(max=dur.size(1) - 1)
    own = proto.gather(1, own_ids.unsqueeze(-1).expand(-1, -1, proto.size(-1)))

    acoustic = F.l1_loss(pred[fm], target[fm])
    matching = F.mse_loss(own[fm], target[fm])
    timing = F.smooth_l1_loss(log_duration[tm], torch.log1p(dur[tm].float()))
    spoken = torch.tensor(
        [not _pause(s) and s not in ('<pad>', '<unk>') for s in vocab.tokens], device=tokens.device
    )[tokens]
    within = fm[:, 1:] & fm[:, :-1] & (own_ids[:, 1:] == own_ids[:, :-1]) & spoken.gather(1, own_ids[:, 1:])
    num = int(within.sum())
    change = F.l1_loss(pred.diff(dim=1)[within], target.diff(dim=1)[within]) if num else pred.sum() * 0

    loss = acoustic + 0.2 * matching + 0.5 * timing + (change if delta else 0)
    parts = {
        'acoustic': float(acoustic.detach()), 'prediction': float(acoustic.detach()),
        'match': float(matching.detach()), 'duration': float(timing.detach()),
        'signed_delta': float(change.detach()), 'pairs': num,
        'one_frame_fraction': float((dur == 1).sum() / tm.sum()),
    }
    return loss, parts, change
