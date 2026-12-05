"""Run only this experiment's own bounded, single-GPU containers."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import time

HERE = Path(__file__).resolve().parent
ROOT = Path('/data/wsl/语音信息合成')
IMAGE = 'sha256:647d7bb04632b49ff12a9716856f087cfb8171f4f42d9d11f8f06b5c1c3399b4'
PREVIOUS = '实验/长跑续训-Kx7mQp/long-24102'
TRAINER = HERE / 'train_delta.py'
LOSS = HERE / 'loss_delta.py'
TOKENS = {'0': '0.0', '01': '0.1', '03': '0.3', '10': '1.0'}
WINDOW_SECONDS = 7200
SMOKE_SECONDS = 150
LEG_SECONDS = 900
PINS = {
    '实验/整句续练对照-001/train_pair.py': '16e030637c96e76845af949cc3564ae978dcd7e18b624328e57d1b4d5ec97e32',
    '实验/层与还原对照-001/features.py': 'f5f04f5515cd141bd97589e0adf3a01963d3d870cd8744b84cbf2a2ff5427e78',
}
RO = (
    '程序/SIP-VoiceClone', '实验/扩量短训-001/packages', '模型/chinese-hubert-base-fce03754',
    *PINS, '实验/还原训练数据-机筛-002/full-train.jsonl', '实验/全库训练数据-001/train-A-all',
    '实验/首轮-001/无配乐还原-001/dev.jsonl', '实验/首轮-001/无配乐还原-001/heldout',
    f'{PREVIOUS}/checkpoint-72000.pt', f'{PREVIOUS}/checkpoint-72000.json',
)


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def read_json(path):
    return json.loads(path.read_bytes())


def put_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def output(args, timeout=8):
    return sp.check_output(args, text=True, timeout=timeout).strip()


def idle_gpus():
    base = ['nvidia-smi', '--format=csv,noheader,nounits']
    apps = output([*base, '--query-compute-apps=gpu_uuid,pid'])
    busy = {row[0].strip() for row in csv.reader(apps.splitlines()) if row}
    rows = output([*base, '--query-gpu=index,uuid,name,memory.used,utilization.gpu'])
    return {int(index): uuid for index, uuid, name, memory, util in csv.reader(rows.splitlines(), skipinitialspace=True)
            if name == 'NVIDIA GeForce RTX 5090' and int(memory) <= 4 and int(util) == 0 and uuid not in busy}


def mounts(directory, resume):
    readonly = [(ROOT / item, ROOT / item) for item in RO]
    readonly += [(TRAINER, TRAINER), (LOSS, LOSS)]
    for name, dest in [('site4', '/tf4'), ('site3', '/gpu-site')]:
        readonly.append((ROOT / '实验/训练数据扩量-001/gpu-runtime' / name, Path(dest)))
    if resume:
        readonly.extend([(resume, resume), (resume.with_suffix('.json'), resume.with_suffix('.json'))])
    result = []
    for src, dest in readonly:
        require(src.exists(), f'Missing read-only mount: {src}')
        result += ['--mount', f'type=bind,src={src},dst={dest},readonly']
    return result + ['--mount', f'type=bind,src={directory},dst={directory}']


def run_arm(token, index, uuid, seed, node, smoke, resume, expiry):
    start = time.monotonic()
    tag = f'smoke-{token}' if smoke else f'run-{seed}-{token}-{node}'
    private = HERE / tag
    private.mkdir(mode=0o700)
    owner = f'sip-delta-{HERE.name.encode().hex()[-16:]}-{tag}'
    seconds = SMOKE_SECONDS if smoke else (LEG_SECONDS * 2 if node == 8000 and not resume else LEG_SECONDS)
    deadline = start + min(seconds, expiry - time.time())
    limit = int(deadline - time.monotonic()) - 20  # allow cleanup within per-arm bound
    require(limit > 0, 'No window left for experiment')
    require(idle_gpus().get(index) == uuid, f'GPU {index} is no longer idle')
    cache = ROOT / '程序/SIP-VoiceClone/vocos-hf/hub'
    packages = ROOT / '实验/扩量短训-001/packages'
    env = {'LOGNAME': 'wsl', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1',
           'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'HF_HUB_CACHE': str(cache), 'CUDA_VISIBLE_DEVICES': '0',
           'PYTHONPATH': f'{packages}:{ROOT}/程序/SIP-VoiceClone:/tf4:/gpu-site'}
    cmd = ['docker', 'create', '--pull=never', '--name', owner, '--label', f'voice.experiment={owner}',
           '--network', 'none', '--read-only', '--user', '1010:1010', '--cpus=8', '--memory=24g',
           '--tmpfs', '/tmp:rw,nosuid,nodev,mode=1777,size=512m', '--gpus', f'device={uuid}',
           '-w', str(ROOT / '程序/SIP-VoiceClone')]
    for key, val in env.items():
        cmd += ['-e', f'{key}={val}']
    cmd += mounts(private, resume)
    cmd += ['--entrypoint', '/usr/bin/timeout', IMAGE, '--kill-after=3s', f'{limit}s',
            'python3', '-B', '-u', str(TRAINER), '--device', 'cuda', '--out', str(private),
            '--seed', str(seed), '--delta-weight', TOKENS[token], '--stop', str(node)]
    if smoke:
        cmd += ['--smoke']
    if resume:
        cmd += ['--resume', str(resume)]
    put_json(HERE / f'{tag}.launch.json', {'cmd': cmd, 'gpu_index': index, 'gpu_uuid': uuid,
                                          'timeout': limit, 'trainer_sha256': sha(TRAINER), 'loss_sha256': sha(LOSS)})
    cid = state = error = None
    removed = False
    try:
        cid = output(cmd)
        require(re.fullmatch('[0-9a-f]{64}', cid), 'Invalid container id')
        output(['docker', 'start', cid])
        output(['docker', 'wait', cid], max(1, deadline - time.monotonic() - 10))
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        try:
            info = json.loads(output(['docker', 'inspect', cid or owner], 3))[0]
            require(info['Config']['Labels'].get('voice.experiment') == owner and info['Name'] == '/' + owner,
                    'Refuse to clean up a different container')
            cid = info['Id']
            if info['State']['Running']:
                output(['docker', 'kill', cid], 3)
                info = json.loads(output(['docker', 'inspect', cid], 3))[0]
            state = info['State']
            with (HERE / f'{tag}.container.log').open('xb') as stream:
                sp.run(['docker', 'logs', cid], stdout=stream, stderr=sp.STDOUT, check=True, timeout=4)
            output(['docker', 'rm', cid], 4)
            removed = True
        except Exception as exc:
            error = f'{error or "cleanup"}; {type(exc).__name__}: {exc}'
        inner = read_json(private / 'exit.json') if (private / 'exit.json').is_file() else None
        ok = (removed and not error and state['ExitCode'] == 0 and inner is not None
              and inner['status'] == 'completed' and inner['exit_code'] == 0
              and inner['update'] == (4 if smoke else node))
        result = {'ok': ok, 'tag': tag, 'gpu_index': index, 'container_state': state, 'removed': removed,
                  'wrapper_error': error, 'inner': inner, 'seconds': round(time.monotonic()-start, 3)}
        put_json(HERE / f'{tag}.container.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check', 'smoke', 'screen', 'extend', 'repeat'])
    parser.add_argument('--gpus', type=int, nargs='+', help='explicit verified eligible device indices')
    parser.add_argument('--decision', type=Path, help='this run’s 4k/8k decision receipt')
    args = parser.parse_args()
    os.umask(0o077)
    require(os.getuid() == 1010 and HERE.stat().st_mode & 0o777 == 0o700, 'Expected private server working dir')
    require(output(['docker', 'image', 'inspect', '--format', '{{.Id}}', IMAGE]) == IMAGE, 'Offline image mismatch')
    for path, digest in PINS.items():
        require(sha(ROOT / path) == digest, f'Frozen code changed: {path}')
    available = idle_gpus()
    if args.mode == 'check':
        mounts(HERE, None)
        print(json.dumps({'available': available, 'trainer_sha256': sha(TRAINER), 'loss_sha256': sha(LOSS)}))
        return 0

    seed, node, tokens = 24301, 4000, ('0', '01', '03', '10')
    if args.mode == 'smoke':
        tokens = ('0', '10')
    if args.mode in ('extend', 'repeat'):
        from decide_delta import LAG_REFERENCE, SCORE_REFERENCE, accepted, load_parent

        require(args.decision is not None and args.decision.resolve().parent == HERE, 'Require in-round decision')
        parent = load_parent(HERE.parent / SCORE_REFERENCE, HERE.parent / LAG_REFERENCE)
        decision = accepted(HERE, args.mode, parent, args.decision)
        winner = next((t for t, w in TOKENS.items() if float(w) == decision['selected_weight']), None)
        require(winner is not None and winner != '0', 'No eligible winner')
        tokens = ('0', winner)
        node = 8000
        seed = 24302 if args.mode == 'repeat' else seed
    require(args.gpus is not None and len(args.gpus) == len(set(args.gpus)) == len(tokens)
            and all(index in available for index in args.gpus), f'Need {len(tokens)} explicitly selected empty cards: {available}')
    window = HERE / 'launch-window.json'
    if args.mode == 'smoke':
        started = time.time()
        put_json(window, {'started': started, 'expiry': started + WINDOW_SECONDS, 'max_concurrent_gpus': 4,
                          'max_leg_seconds': LEG_SECONDS, 'max_smoke_seconds': SMOKE_SECONDS})
    else:
        for token in ('0', '10'):
            tag = f'smoke-{token}'
            require(read_json(HERE / f'{tag}.container.json')['ok'] and
                    read_json(HERE / tag / 'summary.json')['model_optimizer_scheduler_sampler_rng_match_after_next_step'],
                    f'{tag} lacks successful replay evidence')
    expiry = read_json(window)['expiry']
    needed = SMOKE_SECONDS if args.mode == 'smoke' else LEG_SECONDS * (2 if args.mode == 'repeat' else 1)
    require(expiry - time.time() >= needed, 'Insufficient time before shared window expires')
    with ThreadPoolExecutor(max_workers=len(tokens)) as executor:
        jobs = []
        for token, index in zip(tokens, args.gpus, strict=True):
            resume = HERE / f'run-{seed}-{token}-4000/checkpoint-04000.pt' if args.mode == 'extend' else None
            jobs.append(executor.submit(run_arm, token, index, available[index], seed, node,
                                        args.mode == 'smoke', resume, expiry))
        return 0 if all([job.result() for job in jobs]) else 1


if __name__ == '__main__':
    raise SystemExit(main())
