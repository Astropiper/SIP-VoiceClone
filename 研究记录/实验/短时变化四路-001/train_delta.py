"""Four-arm adjacent Mel difference continuation from 24102 +72,000.

Fixed 8,000-update schedule; stop for independent scoring at +4,000.
Derived from the verified train_200k.py to retain full-state replay and pins.
Only decoder weights are loaded from the starting checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path('/data/wsl/语音信息合成')
EXP = ROOT / '实验'
BASE = EXP / '层与还原对照-001'
PAIR = EXP / '整句续练对照-001'
PROJECT = ROOT / '程序/SIP-VoiceClone'
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'
os.environ.setdefault('HF_HUB_CACHE', str(PROJECT / 'vocos-hf/hub'))
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
sys.dont_write_bytecode = True
sys.path[:0] = [str(PAIR), str(BASE), str(PROJECT)]

import numpy as np
import torch

import train_pair as tp
from features import LayerEncoder
from tts.mel import MelDecoder, MelDecoderConfig
from loss_delta import WEIGHTS, delta_objective

# Legacy receipt fields describe the +72k starting weights (global 104,000).
INIT = EXP / '长跑续训-Kx7mQp/long-24102/checkpoint-72000.pt'
INIT_SHA = '1472d4c23ae6a76fdf9901aaea5d6608fdf6870cadf0af9a090698d3383821b6'
INIT_UPDATE, INIT_GLOBAL_UPDATE = 72000, 104000
ENCODER_DIR = ROOT / '模型/chinese-hubert-base-fce03754'
ENCODER_ID = ('hubert:TencentGameMate/chinese-hubert-base@fce0375452b1dd6c080ac3248d423d4d037bc831:'
              'sha256:2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8')
FEATURE_LAYER, FEATURE_DIM = 12, 768
FEATURE_ID = f'{ENCODER_ID}:layer-{FEATURE_LAYER}:dim-{FEATURE_DIM}'
MODEL_CONFIG = {'acoustic_dim': FEATURE_DIM, 'width': 256, 'layers': 4}
TRAIN = EXP / '还原训练数据-机筛-002/full-train.jsonl'
TRAIN_SHA = '015a95e6f143b517ff0aa2d3bb95c804b475690480dafb8a8c4c95e275d367bc'
VALID = EXP / '首轮-001/无配乐还原-001/dev.jsonl'
VALID_SHA = '3d23812040f08d81a5a7f7c16729ab380487dfa9b60f767a769538d8e3ee8977'
VOCOS_REV = '0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21'
VOCOS_PINS = {
    'pytorch_model.bin': '97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a',
    'config.yaml': 'da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc',
}
SEEDS = (24301, 24302)
GLOBAL_RNG_SEED = 0  # Only the separate batch generator varies between arms.
TOTAL, BATCH_SIZE, VALID_EVERY = 8000, 2, 1000
LR, WEIGHT_DECAY = 3e-5, 0.01
WARMUP = 1000  # 1,000 updates ramp from 20% to 100% of LR, then cosine to zero at TOTAL.
NODES = (4000, TOTAL)
FORMAT = 'third-step-delta-v1'
IDENTITY = {
    'parent_checkpoint': str(INIT), 'parent_sha256': INIT_SHA, 'parent_update': INIT_GLOBAL_UPDATE,
    'encoder_sha256': ENCODER_ID, 'feature_id': FEATURE_ID,
    'feature_layer': FEATURE_LAYER, 'feature_dim': FEATURE_DIM, 'model_config': MODEL_CONFIG,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def require_sha(path, expected):
    actual = tp.sha256_file(path)
    require(actual == expected, f'{path}: SHA-256 {actual} != {expected}')


def lr_factor(update):
    if update < WARMUP:
        return 0.2 + 0.8 * (update + 1) / WARMUP
    if update >= TOTAL:
        return 0.0
    progress = (update - WARMUP) / (TOTAL - WARMUP)
    return 0.5 * (1 + math.cos(math.pi * progress))


def pin_vocos():
    cache = Path(os.environ['HF_HUB_CACHE']) / 'models--charactr--vocos-mel-24khz'
    require((cache / 'refs/main').read_text(encoding='utf-8').strip() == VOCOS_REV, 'Vocos revision mismatch')
    for name, digest in VOCOS_PINS.items():
        require_sha(cache / 'snapshots' / VOCOS_REV / name, digest)


def validate_identity(checkpoint, update):
    for key in ('model_config', 'encoder_sha256', 'feature_layer', 'feature_id'):
        require(checkpoint.get(key) == IDENTITY[key], f'Checkpoint {key} mismatch')
    require(checkpoint.get('update') == update, 'Checkpoint update mismatch')


def validate_init(checkpoint):
    validate_identity(checkpoint, INIT_UPDATE)
    require(checkpoint.get('global_update') == INIT_GLOBAL_UPDATE, 'Init global update mismatch')


class Batches:
    """Shuffled epochs from one advancing CPU generator, never seed + epoch."""

    def __init__(self, size, seed):
        self.size = size
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.offset = self.epoch = self.consumed = 0
        self.order = torch.randperm(self.size, generator=self.generator)

    def peek(self):
        return self.order[self.offset:self.offset + BATCH_SIZE].tolist()

    def advance(self):
        self.consumed += 1
        self.offset += BATCH_SIZE
        if self.offset >= self.size:
            self.epoch += 1
            self.offset = 0
            self.order = torch.randperm(self.size, generator=self.generator)

    def state_dict(self):
        return {
            'order': self.order.clone(), 'generator': self.generator.get_state(),
            'offset': self.offset, 'epoch': self.epoch, 'consumed': self.consumed,
        }

    def load_state_dict(self, state):
        self.order = state['order'].clone()
        self.generator.set_state(state['generator'])
        self.offset = state['offset']
        self.epoch = state['epoch']
        self.consumed = state['consumed']


def index_plan(size, seed):
    sampler = Batches(size, seed)
    batches = []
    for _ in range(TOTAL):
        batches.append(sampler.peek())
        sampler.advance()
    return batches


def sha_indices(indices):
    # No seed or other metadata in the digest: hashes actual index sequences.
    return hashlib.sha256(json.dumps(indices, separators=(',', ':')).encode('ascii')).hexdigest()


def rng_state(device):
    state = tp.rng_state(device)
    name, keys, pos, has_gauss, cached = np.random.get_state()
    state['numpy'] = (name, keys.tolist(), pos, has_gauss, cached)
    state['python'] = random.getstate()
    return state


def restore_rng(state, device):
    require(state['device'] == device.type, 'RNG backend mismatch')
    torch.set_rng_state(state['cpu'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['accelerator'], device)
    random.setstate(state['python'])
    name, keys, pos, has_gauss, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))


def assert_same(left, right, what):
    if torch.is_tensor(left):
        require(torch.is_tensor(right) and left.dtype == right.dtype and left.shape == right.shape
                and torch.equal(left.detach().cpu(), right.detach().cpu()), f'{what}: tensor mismatch')
    elif isinstance(left, dict):
        require(isinstance(right, dict) and left.keys() == right.keys(), f'{what}: keys mismatch')
        for key, value in left.items():
            assert_same(value, right[key], f'{what}.{key}')
    elif isinstance(left, (list, tuple)):
        require(type(left) is type(right) and len(left) == len(right), f'{what}: sequence mismatch')
        if all(isinstance(item, (bool, int, float, str)) for item in left):
            require(left == right, f'{what}: sequence values mismatch')
        else:
            for index, (a, b) in enumerate(zip(left, right, strict=True)):
                assert_same(a, b, f'{what}[{index}]')
    else:
        require(type(left) is type(right) and left == right, f'{what}: value mismatch')


def sha_model(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(repr((name, str(value.dtype), tuple(value.shape))).encode('ascii'))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class Training:
    def __init__(self, model_weights, device):
        self.model = MelDecoder(MelDecoderConfig(**MODEL_CONFIG))
        self.model.load_state_dict(model_weights, strict=True)
        self.model.to(device).train()
        self.parameters = tuple(self.model.parameters())
        self.optimizer = torch.optim.AdamW(self.parameters, lr=LR, weight_decay=WEIGHT_DECAY)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_factor)
        self.update = 0
        self.best_loss = math.inf
        self.validation = None

    def next_lr(self):
        lr = LR * lr_factor(self.update)
        require(self.scheduler.last_epoch == self.update and self.scheduler.get_last_lr() == [lr]
                and [group['lr'] for group in self.optimizer.param_groups] == [lr],
                f'Optimizer/scheduler cursor or LR mismatch at +{self.update}')
        return lr

    def step(self, inputs, batch):
        lr = self.next_lr()
        require(lr > 0, 'No further scheduled updates')
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss, mel, delta, frames, pairs = inputs.loss(self.model, batch)
        loss.backward()
        with torch.no_grad():
            gradients = [p.grad for p in self.parameters]
            require(all(grad is not None for grad in gradients), 'Disconnected decoder parameter')
            grad_norm = float(torch.linalg.vector_norm(torch.stack([
                torch.linalg.vector_norm(grad) for grad in gradients
            ])))
            if not math.isfinite(grad_norm) or grad_norm <= 0:
                raise FloatingPointError(f'Non-finite or zero gradient at +{self.update + 1}')
            before = torch.nn.utils.parameters_to_vector(self.parameters)
        self.optimizer.step()
        with torch.no_grad():
            after = torch.nn.utils.parameters_to_vector(self.parameters)
            finite, changed = torch.stack((torch.isfinite(after).all(), (after != before).any())).tolist()
        if not finite or not changed:
            raise FloatingPointError(f'Non-finite or unchanged model after +{self.update + 1}')
        self.scheduler.step()
        self.update += 1
        return {'loss': float(loss.detach()), 'mel_loss': float(mel.detach()),
                'delta_loss': float(delta.detach()), 'mel_frames': frames, 'delta_pairs': pairs, 'lr': lr,
                'next_lr': self.next_lr(), 'gradient_norm': grad_norm}

    def validate(self, inputs):
        self.validation = inputs.validate(self.model)
        self.best_loss = min(self.best_loss, float(self.validation['mel_loss']))
        return self.validation

    def check_optimizer(self):
        require(len(self.optimizer.state) == len(self.parameters), 'Incomplete AdamW state')
        for parameter in self.parameters:
            slot = self.optimizer.state[parameter]
            require(slot.keys() == {'step', 'exp_avg', 'exp_avg_sq'}
                    and slot['step'].item() == self.update, 'Invalid AdamW parameter step')
            for key in ('exp_avg', 'exp_avg_sq'):
                value = slot[key]
                require(value.shape == parameter.shape and value.dtype == parameter.dtype and
                        torch.isfinite(value).all().item(), f'Invalid AdamW moment {key}')


class Inputs:
    def __init__(self, train, valid, hub, extractor, device, weight):
        self.train = tp.CleanDataset(train)
        self.valid = tp.CleanDataset(valid)
        self.valid_batches = tp.validation_batches(len(valid), BATCH_SIZE)
        self.hub, self.extractor, self.device = hub, extractor, device
        self.weight = weight

    def batch(self, indices):
        return next(tp.iter_batches(self.train, [indices]))

    def loss(self, model, batch):
        features, lengths = tp.encode_batch(self.hub, batch['waveforms'], batch['lengths'], self.device)
        target, mel_lengths = tp.extract_mel_targets(
            self.extractor, batch['mel_waveforms'], batch['mel_waveform_lengths'])
        target = target.to(self.device, non_blocking=True)
        mel_lengths = mel_lengths.to(self.device)
        frames = target.size(1)
        prediction = tp.predict_mel(model, features, lengths, mel_lengths, frames, self.hub)
        return delta_objective(prediction, target, tp.mel_valid_mask(mel_lengths, frames), self.weight)

    @torch.no_grad()
    def validate(self, model):
        model.eval()
        try:
            mel_sum = delta_sum = 0.0
            frames = pairs = 0
            for batch in tp.iter_batches(self.valid, self.valid_batches):
                _, mel, delta, n, p = self.loss(model, batch)
                mel_sum += float(mel) * n
                delta_sum += float(delta) * p
                frames += n
                pairs += p
            require(frames > 0 and pairs > 0, 'Empty validation frames or pairs')
            mel, delta = mel_sum / frames, delta_sum / pairs
            return {'loss': mel + self.weight * delta, 'mel_loss': mel, 'delta_loss': delta,
                    'mel_frames': frames, 'delta_pairs': pairs}
        finally:
            model.train()

    @torch.no_grad()
    def fixed_loss(self, model, batch):
        model.eval()
        try:
            loss, _, _, _, _ = self.loss(model, batch)
            return float(loss)
        finally:
            model.train()


def snapshot_name(update, mode):
    return 'smoke-checkpoint.pt' if mode == 'smoke' else f'checkpoint-{update:05d}.pt'


def pending(sampler, update):
    return sampler.peek() if update < TOTAL else None


def cursor_fields(sampler, update):
    return {'epoch': sampler.epoch, 'next_batch': sampler.offset // BATCH_SIZE if update < TOTAL else None,
            'next_batch_indices': pending(sampler, update)}


def read_snapshot(path):
    receipt = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    require(receipt['checkpoint'] == path.name and receipt['bytes'] == path.stat().st_size,
            f'Snapshot filename/size mismatch: {path}')
    require_sha(path, receipt['sha256'])
    checkpoint = tp.load_checkpoint(path, tp.MEL)
    expected_receipt = receipt_fields(checkpoint, path)
    assert_same(expected_receipt, receipt, 'snapshot receipt')
    return checkpoint


def receipt_fields(checkpoint, path):
    keys = ('format', 'mode', 'seed', 'update', 'global_update', 'parent_sha256', 'parent_update',
            'encoder_sha256', 'feature_id', 'feature_layer', 'feature_dim', 'model_config',
            'next_batch_indices', 'next_lr')
    if checkpoint['format'] == FORMAT:
        keys += ('delta_weight',)
    return {'checkpoint': path.name, 'sha256': tp.sha256_file(path), 'bytes': path.stat().st_size,
            **{key: checkpoint[key] for key in keys}}


def save_snapshot(out, state, sampler, settings, runtime, mode, device, batch_digest):
    state.check_optimizer()
    update = state.update
    path = out / snapshot_name(update, mode)
    require(not path.exists() and not path.with_suffix('.json').exists(), f'Will not overwrite {path}')
    payload = {
        'format': FORMAT, 'version': tp.CHECKPOINT_VERSION, 'stage': tp.MEL,
        **IDENTITY, 'update': update, 'global_update': INIT_GLOBAL_UPDATE + update,
        'mode': mode, 'seed': settings['seed'], 'settings': settings, 'runtime': runtime,
        'delta_weight': settings['delta_weight'],
        'model': state.model.state_dict(), 'optimizer': state.optimizer.state_dict(),
        'scheduler': state.scheduler.state_dict(), 'rng': rng_state(device),
        'best_loss': state.best_loss, 'validation': state.validation,
        'sampler': sampler.state_dict(), **cursor_fields(sampler, update),
        'next_lr': state.next_lr(), 'batch_digest': batch_digest,
    }
    tp.atomic_torch_save(path, payload)
    # The adjacent receipt is the publication marker. Do not publish an unreadable file.
    assert_same(payload, tp.load_checkpoint(path, tp.MEL), 'saved snapshot')
    receipt = receipt_fields(payload, path)
    tp.atomic_json(path.with_suffix('.json'), receipt)
    return receipt


def load_training(path, settings, runtime, mode, device, train_length):
    ck = read_snapshot(path)
    require(ck.get('format') == FORMAT and ck.get('mode') == mode and ck.get('seed') == settings['seed'],
            'Snapshot format, run mode or seed mismatch')
    update = ck['update']
    if mode == 'formal':
        require(update in NODES and update < TOTAL, 'Resume requires a nonterminal formal checkpoint')
        consumed = update
    else:
        require(update == settings['smoke_updates'], 'Smoke update counter mismatch')
        consumed = 1  # Repetitions of the fixed first batch only consume one scheduled batch.
    require(path.name == snapshot_name(update, mode), 'Snapshot name does not match its mode/update')
    validate_identity(ck, update)
    for key, value in IDENTITY.items():
        require(ck.get(key) == value, f'Snapshot {key} mismatch')
    require(ck.get('global_update') == INIT_GLOBAL_UPDATE + update, 'Snapshot global update mismatch')
    assert_same(settings, ck['settings'], 'settings')
    require(ck['delta_weight'] == settings['delta_weight'], 'Snapshot delta weight mismatch')
    assert_same(runtime, ck['runtime'], 'runtime')
    # Reconstruct the expected sampler cursor only to validate it; use the deserialized
    # permutation, generator state and cursor for real continuation.
    sampler = Batches(train_length, settings['seed'])
    for _ in range(consumed):
        sampler.advance()
    assert_same(sampler.state_dict(), ck['sampler'], 'saved sampler')
    sampler.load_state_dict(ck['sampler'])
    for key, value in cursor_fields(sampler, update).items():
        require(ck.get(key) == value, f'Snapshot {key} mismatch')
    state = Training(ck['model'], device)
    state.scheduler.load_state_dict(ck['scheduler'])
    state.optimizer.load_state_dict(ck['optimizer'])
    state.update, state.best_loss, state.validation = update, ck['best_loss'], ck['validation']
    state.check_optimizer()
    require(state.next_lr() == ck['next_lr'], 'Saved next LR mismatch')
    restore_rng(ck['rng'], device)
    return state, sampler, ck


def report(stream, record, *, stdout=True):
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    stream.write(line + '\n')
    stream.flush()
    if stdout:
        print(line, flush=True)


def run_formal(out, stream, state, sampler, plan, inputs, settings, runtime, progress, stop):
    receipts = []
    require(state.update < stop, 'Stop node must be beyond the saved update')
    if state.update == 0:
        report(stream, {'split': 'validation', 'update': 0, **state.validate(inputs)})
    while state.update < stop:
        update = state.update + 1
        indices = sampler.peek()
        require(indices == plan[update - 1], f'Scheduled indices mismatch at +{update}')
        progress.update(phase='train', attempted_update=update, attempted_indices=indices)
        batch = inputs.batch(indices)
        digest = tp.batch_digest(batch)
        train = state.step(inputs, batch)
        sampler.advance()
        progress.update(update=update, **cursor_fields(sampler, update))
        report(stream, {'split': 'train', 'update': update, 'indices': indices, 'batch_digest': digest,
                        **train}, stdout=(update == 1 or update % 100 == 0))
        if update % VALID_EVERY == 0:
            progress['phase'] = 'validation'
            report(stream, {'split': 'validation', 'update': update, **state.validate(inputs)})
        if update in NODES:
            progress['phase'] = 'snapshot'
            receipt = save_snapshot(out, state, sampler, settings, runtime, 'formal', inputs.device, digest)
            receipts.append(receipt)
            progress['last_published_checkpoint'] = receipt['checkpoint']
            report(stream, {'event': 'snapshot', **receipt})
    return {'snapshots': receipts, 'final_validation': state.validation, 'best_validation_loss': state.best_loss}


def run_smoke(out, stream, state, sampler, plan, inputs, settings, runtime, progress, initial_model_sha):
    count = settings['smoke_updates']
    device = inputs.device
    indices = sampler.peek()
    require(indices == plan[0], 'Wrong fixed smoke batch')
    progress.update(phase='smoke_fixed_batch', attempted_indices=indices)
    batch = inputs.batch(indices)
    digest = tp.batch_digest(batch)
    initial_loss = inputs.fixed_loss(state.model, batch)
    for i in range(1, count + 1):
        progress['attempted_update'] = i
        train = state.step(inputs, batch)
        progress['update'] = state.update
        report(stream, {'split': 'train', 'update': state.update, 'indices': indices, 'batch_digest': digest, **train})
    final_loss = inputs.fixed_loss(state.model, batch)
    final_model_sha = sha_model(state.model)
    require(final_loss < initial_loss, f'No fixed-batch Mel loss decrease: {initial_loss} -> {final_loss}')
    require(final_model_sha != initial_model_sha, 'Smoke decoder weights did not change')
    sampler.advance()
    next_indices = sampler.peek()
    require(next_indices == plan[1], 'Wrong next smoke indices')
    progress.update(phase='smoke_validation', **cursor_fields(sampler, state.update))
    validation = state.validate(inputs)
    report(stream, {'split': 'validation', 'update': state.update, **validation})
    progress['phase'] = 'smoke_snapshot'
    receipt = save_snapshot(out, state, sampler, settings, runtime, 'smoke', device, digest)
    progress['last_published_checkpoint'] = receipt['checkpoint']
    progress.update(phase='smoke_replay', attempted_update=count + 1, attempted_indices=next_indices)

    next_batch = inputs.batch(next_indices)
    expected_digest = tp.batch_digest(next_batch)
    expected_lr = state.next_lr()
    expected_rng_before = rng_state(device)
    expected_step = state.step(inputs, next_batch)
    sampler.advance()
    expected_rng_after = rng_state(device)

    reload, resumed_sampler, ck = load_training(out / receipt['checkpoint'], settings, runtime,
                                                'smoke', device, len(inputs.train))
    require(reload.update == count and reload.next_lr() == expected_lr, 'Reloaded update or LR mismatch')
    require(sha_model(reload.model) == final_model_sha, 'Reloaded decoder differs before next update')
    require(resumed_sampler.peek() == ck['next_batch_indices'] == next_indices, 'Reloaded next indices differ')
    assert_same(expected_rng_before, rng_state(device), 'restored RNG before replay')
    repeat_validation = inputs.validate(reload.model)
    assert_same(validation, repeat_validation, 'reloaded validation')
    resumed_batch = inputs.batch(resumed_sampler.peek())
    require(tp.batch_digest(resumed_batch) == expected_digest, 'Reloaded next batch content differs')
    assert_same(expected_rng_before, rng_state(device), 'RNG at reloaded update')
    actual_step = reload.step(inputs, resumed_batch)
    resumed_sampler.advance()
    assert_same(expected_step, actual_step, 'replayed update metrics')
    assert_same(state.model.state_dict(), reload.model.state_dict(), 'replayed model')
    assert_same(state.optimizer.state_dict(), reload.optimizer.state_dict(), 'replayed AdamW')
    assert_same(state.scheduler.state_dict(), reload.scheduler.state_dict(), 'replayed schedule')
    assert_same(sampler.state_dict(), resumed_sampler.state_dict(), 'replayed sampler')
    assert_same(expected_rng_after, rng_state(device), 'replayed RNG')
    require(state.update == reload.update == count + 1
            and sha_model(reload.model) != final_model_sha, 'Replayed update did not advance the model')
    proof = {'event': 'smoke_verified', 'saved_update': count, 'replayed_update': reload.update,
             'schedule_updates': TOTAL, 'fixed_batch_indices': indices, 'fixed_batch_sha256': digest,
             'initial_fixed_loss': initial_loss, 'final_fixed_loss': final_loss,
             'initial_model_sha256': initial_model_sha, 'saved_model_sha256': final_model_sha,
             'validation': validation, 'reloaded_validation': repeat_validation,
             'next_batch_indices': next_indices, 'next_batch_sha256': expected_digest,
             'next_lr': expected_lr, 'following_lr': reload.next_lr(), 'replayed_model_sha256': sha_model(reload.model),
             'model_optimizer_scheduler_sampler_rng_match_after_next_step': True,
             'snapshot': receipt}
    report(stream, proof)
    return proof


def run(args, out, stream, progress):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = tp.select_device(args.device)
    runtime = {'type': device.type, 'torch': str(torch.__version__), 'torch_cuda': torch.version.cuda,
               'threads': args.threads, 'numpy': str(np.__version__), 'python': sys.version.split()[0],
               'deterministic_algorithms': True}
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        runtime.update(gpu_name=torch.cuda.get_device_name(device),
                       gpu_capability=list(torch.cuda.get_device_capability(device)))
    progress.update(phase='verify_inputs', device=str(device))
    for path, digest in ((TRAIN, TRAIN_SHA), (VALID, VALID_SHA), (INIT, INIT_SHA)):
        require_sha(path, digest)
    pin_vocos()
    train = tp.read_manifest(TRAIN)
    valid = tp.read_manifest(VALID)
    require(len(train) == 20304 and len(valid) == 2, 'Wrong fixed manifest row counts')
    tp.validate_disjoint_sources(train, valid)
    parent = read_snapshot(INIT)
    validate_init(parent)
    progress['phase'] = 'load_models'
    state = Training(parent['model'], device)  # Never loads the init AdamW, scheduler or RNG.
    del parent
    initial_model_sha = sha_model(state.model)
    hub = LayerEncoder(tp.freeze(tp.load_hubert(ENCODER_DIR, device)), FEATURE_LAYER)
    try:
        require(hub.content_id == ENCODER_ID and hub.layer == FEATURE_LAYER and hub.dim == FEATURE_DIM
                and f'{hub.feature_id}:dim-{hub.dim}' == FEATURE_ID, 'Loaded HuBERT feature identity mismatch')
        vocos = tp.load_vocos()
        extractor = tp.freeze(vocos.feature_extractor.cpu())
        del vocos
        inputs = Inputs(train, valid, hub, extractor, device, args.delta_weight)
        plans = {seed: index_plan(len(train), seed) for seed in SEEDS}
        require(plans[SEEDS[0]] != plans[SEEDS[1]], 'Repeat seed has the same schedule')
        plan = plans[args.seed]
        settings = {
            'seed': args.seed, 'global_rng_seed': GLOBAL_RNG_SEED, 'updates': TOTAL,
            'batch_size': BATCH_SIZE, 'accumulate': 1, 'lr': LR, 'weight_decay': WEIGHT_DECAY,
            'optimizer': 'AdamW', 'schedule': '1,000-step 20%-to-100% warmup, then cosine to zero at 8,000',
            'warmup_updates': WARMUP, 'eval_every': VALID_EVERY, 'save_at': list(NODES),
            'manifest_sha256': [TRAIN_SHA, VALID_SHA], 'vocos_revision': VOCOS_REV, 'vocos_sha256': VOCOS_PINS,
            'indices_sha256': sha_indices(plan), 'objective': 'masked Mel L1 + delta weight * signed 1-hop Delta L1',
            'delta_weight': args.delta_weight, 'delta_lag_frames': 1,
            'smoke_updates': args.smoke_updates if args.smoke else None,
        }
        mode = progress['mode']
        resume_sha = tp.sha256_file(args.resume) if args.resume is not None else None
        tp.atomic_json(out / 'protocol.json', {
            'format': FORMAT, 'mode': mode, **IDENTITY, 'settings': settings, 'runtime': runtime,
            'device': str(device), 'initial_model_sha256': initial_model_sha,
            'inputs': {'train': {'path': str(TRAIN), 'sha256': TRAIN_SHA, 'clips': len(train),
                                 'sources': len({c.source for c in train})},
                       'valid': {'path': str(VALID), 'sha256': VALID_SHA, 'clips': len(valid),
                                 'sources': len({c.source for c in valid})},
                       'vocos_cache': os.environ['HF_HUB_CACHE']},
            'sampling': {str(seed): {'indices_sha256': sha_indices(batches), 'first_indices': batches[0]}
                         for seed, batches in plans.items()},
            'initialization': ('strict 24102 +72,000 decoder weights; fresh AdamW and 8k schedule'
                               if args.resume is None else 'complete delta experiment state'),
            'resume_checkpoint': str(args.resume) if args.resume is not None else None,
            'resume_sha256': resume_sha,
            'stop_update': None if args.smoke else args.stop,
        })
        if args.resume is None:
            random.seed(GLOBAL_RNG_SEED)
            np.random.seed(GLOBAL_RNG_SEED)
            torch.manual_seed(GLOBAL_RNG_SEED)
            sampler = Batches(len(train), args.seed)
        else:
            progress['phase'] = 'resume'
            del state
            state, sampler, ck = load_training(args.resume, settings, runtime, mode, device, len(train))
            require_sha(args.resume, resume_sha)
            report(stream, {'event': 'resumed', 'update': state.update, 'next_lr': state.next_lr(),
                            'validation_at_snapshot': ck['validation'], **cursor_fields(sampler, state.update)})
        progress.update(update=state.update, **cursor_fields(sampler, state.update))
        if args.smoke:
            return run_smoke(out, stream, state, sampler, plan, inputs, settings, runtime, progress, initial_model_sha)
        return run_formal(out, stream, state, sampler, plan, inputs, settings, runtime, progress, args.stop)
    finally:
        hub.close()


class Interrupted(KeyboardInterrupt):
    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


def interrupt(signum, _frame):
    raise Interrupted(signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--delta-weight', type=float, choices=WEIGHTS, required=True)
    parser.add_argument('--stop', type=int, choices=NODES, default=NODES[0])
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--out', '--output-dir', type=Path, required=True, help='new or empty private run directory')
    parser.add_argument('--threads', type=int, default=4, help='CPU intra-op threads (default: 4)')
    parser.add_argument('--resume', type=Path, help='named long-run .pt with its adjacent .json receipt')
    parser.add_argument('--smoke', action='store_true', help='isolated fixed-batch save/reload check; no formal snapshots')
    parser.add_argument('--smoke-updates', type=int, choices=range(1, 21),
                        help='repeated updates on the first real batch (default: 4; uses formal LR)')
    args = parser.parse_args()
    if args.threads < 1 or (not args.smoke and args.smoke_updates is not None) or (args.smoke and args.resume):
        parser.error('Require positive --threads; --smoke-updates requires --smoke; --smoke and --resume are exclusive')
    if args.smoke and args.smoke_updates is None:
        args.smoke_updates = 4
    os.umask(0o077)
    out = args.out.expanduser().resolve()
    if args.resume is not None:
        args.resume = args.resume.expanduser().resolve(strict=True)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not any(out.iterdir()), f'Will not reuse nonempty output directory: {out}')
    started = time.monotonic()
    progress = {'status': 'running', 'mode': 'smoke' if args.smoke else 'formal', 'seed': args.seed,
                'delta_weight': args.delta_weight,
                'phase': 'startup', 'update': 0, 'last_published_checkpoint': None}
    # Exclusive creation also prevents simultaneous processes from claiming one empty directory.
    with (out / 'metrics.jsonl').open('x', encoding='utf-8') as stream:
        handler = signal.signal(signal.SIGTERM, interrupt)
        try:
            result = run(args, out, stream, progress)
            tp.atomic_json(out / 'summary.json', {'status': 'completed', 'seed': args.seed,
                                                 'mode': progress['mode'], **result})
            progress.update(status='completed', exit_code=0, phase='completed')
        except Interrupted as exc:
            progress.update(status='interrupted', exit_code=128 + exc.signum, error=str(exc))
            raise SystemExit(progress['exit_code']) from None
        except KeyboardInterrupt:
            progress.update(status='interrupted', exit_code=130, error='KeyboardInterrupt')
            raise SystemExit(130) from None
        except Exception as exc:
            progress.update(status='failed', exit_code=1, error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            signal.signal(signal.SIGTERM, handler)
            progress['elapsed_seconds'] = time.monotonic() - started
            tp.atomic_json(out / 'exit.json', progress)


if __name__ == '__main__':
    main()
