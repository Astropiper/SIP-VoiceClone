"""Pinned input-layer comparison interface; independent of the production entry points."""
import json
import math
import os
from pathlib import Path
import sys
from functools import lru_cache

ROOT = Path('/data/wsl/语音信息合成')
EXP = ROOT / '实验'
PROJECT = ROOT / '程序/SIP-VoiceClone'
PAIR = EXP / '整句续练对照-001'
BASE = EXP / '层与还原对照-001'
TRAIN = EXP / '还原训练数据-机筛-002/full-train.jsonl'
VALID = EXP / '首轮-001/无配乐还原-001/dev.jsonl'
DEV = PAIR / 'cases.jsonl'
ENCODER = ROOT / '模型/chinese-hubert-base-fce03754'
ENCODER_ID = ('hubert:TencentGameMate/chinese-hubert-base@fce0375452b1dd6c080ac3248d423d4d037bc831:'
              'sha256:2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8')
CACHE = PROJECT / 'vocos-hf/hub'
VOCOS_REV = '0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21'
PINS = {
    TRAIN: '015a95e6f143b517ff0aa2d3bb95c804b475690480dafb8a8c4c95e275d367bc',
    VALID: '3d23812040f08d81a5a7f7c16729ab380487dfa9b60f767a769538d8e3ee8977',
    DEV: '02f0fa2a31a03ba6f6314282a45508f4053234ecbf4835b9cdf78a2e57a46cc6',
    PAIR / 'train_pair.py': '16e030637c96e76845af949cc3564ae978dcd7e18b624328e57d1b4d5ec97e32',
    BASE / 'features.py': 'f5f04f5515cd141bd97589e0adf3a01963d3d870cd8744b84cbf2a2ff5427e78',
}
VOCOS_PINS = {
    'pytorch_model.bin': '97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a',
    'config.yaml': 'da9033922f969a47f0c160010226919e59f27761fd5066f3828d46de6650b0fc',
}
ARMS = ('l6', 'l12', 'both')
ARM_SLOTS = {'l6': (6, 6), 'l12': (12, 12), 'both': (6, 12)}
CONFIG = {'acoustic_dim': 1536, 'width': 128, 'layers': 2}
SEED, STEPS, BATCH_SIZE = 24311, 2000, 2
FORMAT = 'third-step-input-layers-v1'

for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'
os.environ['HF_HUB_CACHE'] = str(CACHE)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
sys.dont_write_bytecode = True
sys.path[:0] = [str(PAIR), str(BASE), str(PROJECT)]

import torch
import train_pair as tp
from features import LayerEncoder
from tts.mel import MelDecoder, MelDecoderConfig


def require(ok, message):
    if not ok:
        raise ValueError(message)


def json_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def audio_path(list_path, row):
    return (list_path.parent / row['audio']).resolve()


@lru_cache(maxsize=1)
def read_dev():
    require(tp.sha256_file(DEV) == PINS[DEV], 'Fixed development manifest differs')
    rows = json_rows(DEV)
    require(len(rows) == 9 and len({row['source'] for row in rows}) == 4, 'Development coverage changed')
    for row in rows:
        path = audio_path(DEV, row)
        require(path.parent == PAIR / 'case-audio' and not any('封存' in str(row[key]) for key in ('audio', 'source')),
                'Unexpected development path/source')
        require(tp.sha256_file(path) == row['sha256'], 'Development audio digest differs')
    return rows


@lru_cache(maxsize=1)
def preflight():
    for path, digest in PINS.items():
        require(tp.sha256_file(path) == digest, f'Pinned input mismatch: {path.name}')
    vocos_cache = CACHE / 'models--charactr--vocos-mel-24khz'
    require((vocos_cache / 'refs/main').read_text().strip() == VOCOS_REV, 'Vocos revision changed')
    for name, digest in VOCOS_PINS.items():
        require(tp.sha256_file(vocos_cache / 'snapshots' / VOCOS_REV / name) == digest, f'Vocos digest differs: {name}')
    splits = ((TRAIN, json_rows(TRAIN), 20304), (VALID, json_rows(VALID), 2), (DEV, read_dev(), 9))
    seen_scenes, seen_paths, seen_files, seen_pcm = set(), set(), set(), set()
    audit = {}
    for path, rows, count in splits:
        require(len(rows) == count, f'Unexpected manifest row count: {path.name}')
        scenes = {row['source'] for row in rows}
        paths = {audio_path(path, row) for row in rows}
        files = {(row.get('sha256') if path != VALID else tp.sha256_file(audio_path(path, row))) for row in rows} - {None}
        pcm = {row['pcm_sha256'] for row in rows if row.get('pcm_sha256')}
        require(len(paths) == count and not (scenes & seen_scenes or paths & seen_paths or files & seen_files or pcm & seen_pcm),
                f'Cross-split overlap or duplicate path: {path.name}')
        require(not any('封存' in str(item) for item in scenes | paths), 'Sealed material is outside this experiment')
        seen_scenes.update(scenes)
        seen_paths.update(paths)
        seen_files.update(files)
        seen_pcm.update(pcm)
        audit[str(path.relative_to(ROOT))] = {'clips': count, 'scenes': len(scenes), 'file_digests': len(files),
                                            'recorded_pcm_digests': len(pcm), 'manifest_sha256': PINS[path]}
    return {'manifests': audit, 'scene_path_and_available_hashes_disjoint': True,
            'near_duplicate_scan': False, 'encoder_id': ENCODER_ID, 'vocos_revision': VOCOS_REV,
            'vocos_pins': VOCOS_PINS}


class PairedEncoder:
    def __init__(self, base):
        self.early = LayerEncoder(base, 6)
        self.first_frame_seconds = base.first_frame_seconds
        self.frame_step_seconds = base.frame_step_seconds
        self.final = None
        self.final_hook = base.register_forward_hook(self.capture_final)

    def capture_final(self, _module, _args, output):
        self.final = output[0]

    def __call__(self, waveforms, lengths):
        self.final = None
        early, valid = self.early(waveforms, lengths)
        final = self.final
        self.final = None
        self.early._capture = None
        require(final is not None and final.shape == early.shape and early.size(-1) == 768, 'Paired layer capture failed')
        return torch.cat((early, final), dim=-1), valid

    def close(self):
        self.final_hook.remove()
        self.early.close()


def make_hub(device):
    base = tp.freeze(tp.load_hubert(ENCODER, device))
    require(base.content_id == ENCODER_ID and base.dim == 768, 'Wrong frozen HuBERT model')
    return PairedEncoder(base)


def encode_layers(hub, batch, device):
    joined, lengths = tp.encode_batch(hub, batch['waveforms'], batch['lengths'], device)
    early, late = joined.split(768, dim=-1)
    return {6: early, 12: late}, lengths


def arm_features(encoded, arm):
    first, second = ARM_SLOTS[arm]
    return torch.cat((encoded[first], encoded[second]), dim=-1) / math.sqrt(2)


def make_decoder():
    return MelDecoder(MelDecoderConfig(**CONFIG))


def predict(model, arm, encoded, lengths, mel_lengths, frames, hub):
    return tp.predict_mel(model, arm_features(encoded, arm), lengths, mel_lengths, frames, hub)
