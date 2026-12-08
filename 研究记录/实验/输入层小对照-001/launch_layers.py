"""Bounded launch of only this run's own one-GPU container."""
import csv
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = Path('/data/wsl/语音信息合成')
IMAGE = 'sha256:647d7bb04632b49ff12a9716856f087cfb8171f4f42d9d11f8f06b5c1c3399b4'
MOUNTS = (
    '程序/SIP-VoiceClone', '实验/扩量短训-001/packages', '模型/chinese-hubert-base-fce03754',
    '实验/整句续练对照-001/train_pair.py', '实验/整句续练对照-001/cases.jsonl', '实验/整句续练对照-001/case-audio',
    '实验/层与还原对照-001/features.py', '实验/还原训练数据-机筛-002/full-train.jsonl',
    '实验/全库训练数据-001/train-A-all', '实验/首轮-001/无配乐还原-001/dev.jsonl',
    '实验/首轮-001/无配乐还原-001/heldout',
)


def output(argv, timeout=8):
    return sp.check_output(argv, text=True, timeout=timeout).strip()


def idle():
    prefix = ['nvidia-smi', '--format=csv,noheader,nounits']
    apps = output(prefix + ['--query-compute-apps=gpu_uuid,pid'])
    busy = {row[0].strip() for row in csv.reader(apps.splitlines()) if row}
    cards = output(prefix + ['--query-gpu=index,uuid,name,memory.used,utilization.gpu'])
    return {int(i): u for i, u, name, mem, util in csv.reader(cards.splitlines(), skipinitialspace=True)
            if name == 'NVIDIA GeForce RTX 5090' and int(mem) <= 4 and int(util) == 0 and u not in busy}


def main():
    mode, tag = sys.argv[1:]
    if mode not in ('smoke', 'formal') or not tag.startswith(mode) or not tag.replace('-', '').isalnum():
        raise ValueError('Expected smoke|formal and a new tag starting with that mode')
    if os.getuid() != 1010 or not HERE.name.startswith('输入层小对照-') or HERE.stat().st_mode & 0o777 != 0o700:
        raise RuntimeError('Expected own private experiment directory')
    available = idle()
    time.sleep(1)
    cards = {i: u for i, u in idle().items() if available.get(i) == u}
    if not cards:
        raise RuntimeError('No eligible idle GPU')
    idx = max(cards)
    owner = f'sip-layers-{HERE.name.rsplit("-", 1)[1].lower()}-{tag}'
    out = HERE / tag
    limit = 120 if mode == 'smoke' else 900
    receipt = HERE / f'{tag}.container.json'
    if receipt.exists() or out.exists():
        raise FileExistsError(tag)
    env = {'LOGNAME': 'wsl', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1',
           'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'CUDA_VISIBLE_DEVICES': '0', 'PYTHONPATH': f'{ROOT}/实验/扩量短训-001/packages:{ROOT}/程序/SIP-VoiceClone:/tf4:/gpu-site'}
    cmd = ['docker', 'create', '--pull=never', '--name', owner, '--label', f'voice.experiment={owner}',
           '--network', 'none', '--read-only', '--user', '1010:1010', '--cpus=8', '--memory=24g',
           '--tmpfs', '/tmp:rw,nosuid,nodev,mode=1777,size=512m', '--gpus', f'device={cards[idx]}']
    for key, value in env.items():
        cmd += ['-e', f'{key}={value}']
    mounts = [(ROOT / item, ROOT / item) for item in MOUNTS]
    mounts.extend((ROOT / '实验/训练数据扩量-001/gpu-runtime' / src, Path(dest))
                  for src, dest in [('site4', '/tf4'), ('site3', '/gpu-site')])
    for src, dest in mounts:
        if not src.exists():
            raise FileNotFoundError(src)
        cmd += ['--mount', f'type=bind,src={src},dst={dest},readonly']
    cmd += ['--mount', f'type=bind,src={HERE},dst={HERE}', '--entrypoint', '/usr/bin/timeout', IMAGE,
            '--kill-after=3s', f'{limit - 8}s', 'python3', '-B', '-u', str(HERE / 'run_layers.py'),
            '--mode', mode, '--out', str(out)]
    if idle().get(idx) != cards[idx]:
        raise RuntimeError(f'Card {idx} became busy')
    started = time.monotonic()
    cid = output(cmd)
    state = None
    removed = False
    error = None
    try:
        output(['docker', 'start', cid])
        output(['docker', 'wait', cid], limit)
    except (sp.SubprocessError, OSError) as exc:
        error = repr(exc)
    finally:
        def inspect():
            info = json.loads(output(['docker', 'inspect', cid], 4))[0]
            if info['Config']['Labels'].get('voice.experiment') != owner or info['Name'] != '/' + owner:
                raise RuntimeError('Refusing unrelated container')
            return info['State']

        state = inspect()
        if state['Running']:
            output(['docker', 'kill', cid], 4)
            state = inspect()
        try:
            with (HERE / f'{tag}.container.log').open('xb') as stream:
                sp.run(['docker', 'logs', cid], stdout=stream, stderr=sp.STDOUT, check=True, timeout=6)
        finally:
            output(['docker', 'rm', cid], 4)
            removed = True
    inner_path = out / 'exit.json'
    inner = json.loads(inner_path.read_bytes()) if inner_path.is_file() else None
    ok = (not error and removed and state['ExitCode'] == 0 and inner and inner.get('status') == 'completed'
          and inner.get('update') == (4 if mode == 'smoke' else 2000))
    result = {'ok': bool(ok), 'tag': tag, 'gpu': idx, 'gpu_uuid': cards[idx], 'seconds': time.monotonic() - started,
              'removed': removed, 'container_exit': state['ExitCode'], 'inner': inner, 'error': error}
    receipt.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    os.umask(0o077)
    sys.exit(main())
