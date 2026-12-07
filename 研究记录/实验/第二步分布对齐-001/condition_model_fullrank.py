"""Character-time-conditioned acoustic regression and conditional flow models."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab_size: int
    width: int = 192
    blocks: int = 6
    acoustic_dim: int = 768
    field_width: int = 0
    delta_weight: float = 0.5
    var_weight: float = 0.1


class ResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.condition = nn.Linear(width, width * 2)
        self.conv = nn.Conv1d(width, width * 2, 5, padding=2 * dilation, dilation=dilation)
        self.output = nn.Linear(width, width)

    def forward(self, x, condition, valid):
        shift, scale = self.condition(condition).chunk(2, -1)
        hidden = self.norm(x) * (1 + .1 * scale) + shift
        hidden = self.conv(hidden.masked_fill(~valid[:, :, None], 0).transpose(1, 2)).transpose(1, 2)
        value, gate = hidden.chunk(2, -1)
        value = F.gelu(value) * gate.sigmoid()
        return (x + self.output(value)).masked_fill(~valid[:, :, None], 0)

def _random(shape, generator, device, uniform=False):
    if generator is None:
        return (torch.rand(shape, device=device) if uniform else torch.randn(shape, device=device))
    if generator.device.type == device.type:
        return (torch.rand(shape, generator=generator, device=device) if uniform
                else torch.randn(shape, generator=generator, device=device))
    value = torch.rand(shape, generator=generator) if uniform else torch.randn(shape, generator=generator)
    return value.to(device)



class Model(nn.Module):
    def __init__(self, config, center, scale):
        super().__init__()
        self.config = config
        width = config.width
        field_width = int(config.field_width or width)
        self.field_width = field_width
        self.register_buffer('center', center.clone())
        self.register_buffer('scale', scale.clone())
        self.embedding = nn.Embedding(config.vocab_size, width, padding_idx=0)
        self.text_context = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.text_norm = nn.LayerNorm(width)
        self.duration = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.duration[-1].weight)
        nn.init.constant_(self.duration[-1].bias, math.log1p(8))
        self.phase = nn.Linear(4, width)
        self.condition_proj = nn.Linear(width, field_width) if field_width != width else nn.Identity()
        self.time = nn.Sequential(nn.Linear(32, field_width), nn.SiLU(), nn.Linear(field_width, field_width))
        self.input = nn.Linear(config.acoustic_dim, field_width)
        self.blocks = nn.ModuleList([ResidualBlock(field_width, 2 ** (i % 3)) for i in range(config.blocks)])
        self.output_norm = nn.LayerNorm(field_width)
        self.output = nn.Linear(field_width, config.acoustic_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def encode(self, tokens, lengths):
        valid = torch.arange(tokens.shape[1], device=tokens.device)[None] < lengths[:, None]
        embedding = self.embedding(tokens)
        packed = nn.utils.rnn.pack_padded_sequence(embedding, lengths.cpu(), batch_first=True, enforce_sorted=False)
        context, _ = self.text_context(packed)
        context, _ = nn.utils.rnn.pad_packed_sequence(context, batch_first=True, total_length=tokens.shape[1])
        hidden = self.text_norm(embedding + context).masked_fill(~valid[:, :, None], 0)
        return hidden, self.duration(hidden).squeeze(-1), valid

    def expand(self, hidden, durations, max_frames=None):
        lengths = durations.sum(1)
        if max_frames is not None:
            lengths = lengths.clamp_max(max_frames)
        n = int(lengths.max())
        frames = torch.arange(n, device=hidden.device)[None].expand(hidden.shape[0], -1).contiguous()
        ends = durations.cumsum(1).contiguous()
        slots = torch.searchsorted(ends, frames, right=True).clamp_max(durations.shape[1] - 1)
        span = durations.gather(1, slots).clamp_min(1)
        phase = (frames - ends.gather(1, slots) + span + .5) / span
        relative = frames / lengths[:, None].clamp_min(1)
        positional = torch.stack((phase, (phase * math.pi).sin(), (phase * math.pi).cos(), relative), -1)
        condition = hidden.gather(1, slots[:, :, None].expand(-1, -1, hidden.shape[-1])) + self.phase(positional)
        valid = frames < lengths[:, None]
        return condition.masked_fill(~valid[:, :, None], 0), lengths, valid

    def field(self, state, time, condition, valid):
        frequency = torch.exp(torch.arange(16, device=state.device) * (-math.log(10000) / 15))
        angle = time[:, None] * frequency[None] * 1000
        time_embedding = self.time(torch.cat((angle.sin(), angle.cos()), -1))[:, None]
        cond = self.condition_proj(condition) + time_embedding
        hidden = self.input(state).masked_fill(~valid[:, :, None], 0)
        for block in self.blocks:
            hidden = block(hidden, cond, valid)
        return self.output(self.output_norm(hidden)).masked_fill(~valid[:, :, None], 0)

    def loss(self, tokens, lengths, features, feature_lengths, durations, arm, noise_generator,
             duration_weight=0.1, total_duration_weight=0.0):
        hidden, log_duration, token_valid = self.encode(tokens, lengths)
        condition, n, valid = self.expand(hidden, durations, features.shape[1])
        if not torch.equal(n, feature_lengths):
            raise ValueError('Duration/frame contract mismatch')
        target = (features[:, :condition.shape[1]] - self.center) / self.scale
        duration_loss = F.smooth_l1_loss(log_duration[token_valid], torch.log1p(durations[token_valid].float()))
        if arm == 'direct':
            prediction = self.field(
                torch.zeros_like(target), torch.ones(target.shape[0], device=target.device), condition, valid
            )
            acoustic = F.mse_loss(prediction[valid], target[valid])
            delta_prediction = prediction[:, 1:] - prediction[:, :-1]
            delta_target = target[:, 1:] - target[:, :-1]
            delta_valid = valid[:, 1:] & valid[:, :-1]
            if bool(delta_valid.any()):
                delta_loss = F.mse_loss(delta_prediction[delta_valid], delta_target[delta_valid])
            else:
                delta_loss = acoustic.new_zeros(())
            var_losses = []
            for index in range(prediction.shape[0]):
                mask = valid[index]
                if int(mask.sum()) < 2:
                    continue
                predicted_var = prediction[index][mask].var(dim=0, unbiased=False)
                target_var = target[index][mask].var(dim=0, unbiased=False)
                var_losses.append(F.l1_loss(torch.log(predicted_var + 1e-6), torch.log(target_var + 1e-6)))
            var_loss = torch.stack(var_losses).mean() if var_losses else acoustic.new_zeros(())
            acoustic = acoustic + self.config.delta_weight * delta_loss + self.config.var_weight * var_loss
        elif arm == 'flow':
            noise = _random(target.shape, noise_generator, target.device)
            time = _random((target.shape[0],), noise_generator, target.device, uniform=True)
            state = target * time[:, None, None] + noise * (1 - time[:, None, None])
            velocity = target - noise
            prediction = self.field(state, time, condition, valid)
            acoustic = F.mse_loss(prediction[valid], velocity[valid])
        else:
            raise ValueError('Unknown generation task')
        total_duration_loss = acoustic.new_zeros(())
        if total_duration_weight:
            predicted = torch.expm1(log_duration.clamp(0, math.log1p(features.shape[1]))).round().long().clamp_min(1)
            predicted = predicted.masked_fill(~token_valid, 0)
            true = durations.masked_fill(~token_valid, 0)
            total_duration_loss = F.smooth_l1_loss(
                torch.log1p(predicted.sum(1).float()), torch.log1p(true.sum(1).float()))
        return (acoustic + duration_weight * duration_loss
                + total_duration_weight * total_duration_loss), acoustic, duration_loss

    @torch.inference_mode()
    def generate(self, tokens, lengths, arm, seed=22001, steps=32, cap=640, durations=None):
        hidden, log_duration, token_valid = self.encode(tokens, lengths)
        borrowed_durations = durations is not None
        if durations is None:
            durations = torch.expm1(log_duration.clamp(0, math.log1p(cap))).round().long().clamp_min(1)
            durations = durations.masked_fill(~token_valid, 0)
        condition, n, valid = self.expand(hidden, durations, cap)
        shape = (tokens.shape[0], condition.shape[1], self.config.acoustic_dim)
        if arm == 'direct':
            state = self.field(hidden.new_zeros(shape), hidden.new_ones(tokens.shape[0]), condition, valid)
        elif arm == 'flow':
            generator = torch.Generator(device=hidden.device).manual_seed(seed)
            state = torch.randn(shape, generator=generator, device=hidden.device).masked_fill(~valid[:, :, None], 0)
            for step in range(steps):
                time = hidden.new_full((tokens.shape[0],), (step + .5) / steps)
                state = (state + self.field(state, time, condition, valid) / steps).masked_fill(~valid[:, :, None], 0)
        else:
            raise ValueError('Unknown arm')
        return state * self.scale + self.center, n, durations.sum(1) > cap, durations, borrowed_durations
