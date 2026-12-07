#!/usr/bin/env python3
"""Launch the CPU-only clean sub-segment expansion with an absolute deadline."""
import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT = Path('/data/wsl/语音信息合成')
HERE = Path(__file__).resolve().parent
CODE = ROOT / '程序/SIP-VoiceClone'
RUNTIME = ROOT / '实验/训练数据扩量-001/gpu-runtime'
CPU_SITE = ROOT / 'runtime/voicedata-cpu/venv/lib/python3.12/site-packages'
IMAGE = 'sha256:647d7bb04632b49ff12a9716856f087cfb8171f4f42d9d11f8f06b5c1c3399b4'
DEADLINE = 1796620380


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=1800)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(HERE):
        raise SystemExit('Output must stay inside the experiment directory')
    hard_end = min(DEADLINE - 20, time.time() + args.seconds)
    remaining = int(hard_end - time.time())
    if remaining < 60:
        raise SystemExit('Deadline too close')
    command = ['docker', 'run', '--rm', '--name', 'voice-t29-' + args.name,
               '--pull=never', '--network', 'none', '--read-only', '--user', '1010:1010',
               '--cpus', str(min(args.workers, 8)), '--tmpfs', '/tmp:rw,nosuid,nodev,mode=1777',
               '-e', 'LOGNAME=wsl', '-e', 'OMP_NUM_THREADS=1',
               '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'MKL_NUM_THREADS=1',
               '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'HF_HUB_OFFLINE=1', '-e', 'TRANSFORMERS_OFFLINE=1',
               '-e', f'PYTHONPATH={ROOT}/实验/扩量短训-001/packages:{ROOT}/程序/UCAS-Speech-Dataset:/tf4:/gpu-site:/cpu-site',
               '-v', f'{ROOT}:{ROOT}:ro', '-v', f'{RUNTIME}/site4:/tf4:ro',
               '-v', f'{RUNTIME}/site3:/gpu-site:ro', '-v', f'{CPU_SITE}:/cpu-site:ro',
               '-v', f'{HERE}:{HERE}:rw', '-w', str(HERE),
               '--entrypoint', '/usr/bin/timeout', IMAGE, '--signal=TERM', '--kill-after=10s',
               str(remaining) + 's', 'python3', '-B', '-u', str(HERE / 'expand_data.py'),
               '--out', str(out), '--workers', str(min(args.workers, 8)), '--deadline', str(hard_end - 30)]
    if args.limit:
        command += ['--limit', str(args.limit)]
    (HERE / 'launches').mkdir(exist_ok=True)
    destination = HERE / 'launches' / (args.name + '.json')
    if destination.exists():
        raise FileExistsError(destination)
    started = time.time()
    destination.write_text(json.dumps({'command': command, 'started': started, 'hard_end': hard_end}, indent=2) + '\n')
    with (HERE / 'launches' / (args.name + '.log')).open('x', buffering=1) as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            print(line, end='', flush=True)
        code = process.wait()
    destination.write_text(json.dumps({'command': command, 'started': started, 'finished': time.time(),
                                       'exit_code': code, 'hard_end': hard_end}, indent=2) + '\n')
    raise SystemExit(code)


if __name__ == '__main__':
    main()
