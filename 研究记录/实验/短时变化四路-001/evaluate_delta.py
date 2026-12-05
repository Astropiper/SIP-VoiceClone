"""Score completed Delta nodes on CPU, keeping an exit receipt for each pass."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/data/wsl/语音信息合成')
HERE = Path(__file__).resolve().parent
PRIOR = ROOT / '实验/第三步追加训练-TYfBNu'
PROTOCOL = PRIOR / 'baseline-evaluation-003/protocol.json'
PROTOCOL_SHA = 'ffe46e553fbbe5b6d42a995fc1a82fe9a91b2b80ee043df3844ed26e10967196'
CPU = ROOT / 'runtime/voicedata-cpu/venv/bin/python'
SRC = ROOT / '程序/SIP-VoiceClone'


def run(script, label, checkpoint, deadline, extra, env):
    args = [str(CPU), '-Bu', str(HERE / script), '--checkpoint', str(checkpoint),
            '--out', str(HERE / label), *extra]
    started = time.monotonic()
    with (HERE / f'{label}.log').open('xb') as log:
        status = 124
        milliseconds_left = deadline - time.time()
        try:
            if milliseconds_left > 0:
                status = subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        timeout=min(600, milliseconds_left), check=False).returncode
        except subprocess.TimeoutExpired:
            pass
        except OSError as exc:
            log.write(str(exc).encode())
            status = 126
    receipt = {'exit_code': status, 'seconds': time.monotonic() - started, 'command': args}
    with (HERE / f'{label}.exit.json').open('x', encoding='utf-8') as fp:
        json.dump(receipt, fp, ensure_ascii=False, allow_nan=False)
    print(json.dumps({'stage': label, **receipt}, ensure_ascii=False), flush=True)
    return status == 0 and (HERE / label / 'result.json').is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(24301, 24302), required=True)
    parser.add_argument('--node', type=int, choices=(4000, 8000), required=True)
    parser.add_argument('--arms', nargs='+', choices=('0', '01', '03', '10'), required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if HERE.stat().st_mode & 0o777 != 0o700 or len(set(args.arms)) != len(args.arms):
        raise ValueError('Expected private server run and distinct arms')
    window = json.loads((HERE / 'launch-window.json').read_bytes())
    tag = f'{args.seed}-{{}}-{args.node}'
    nodes = {}
    for arm in args.arms:
        node = tag.format(arm)
        wrapper = json.loads((HERE / f'run-{node}.container.json').read_bytes())
        if not wrapper['ok'] or wrapper['inner']['update'] != args.node:
            raise ValueError(f'Training node did not succeed: {node}')
        checkpoint = HERE / f'run-{node}' / f'checkpoint-{args.node:05d}.pt'
        if not checkpoint.is_file() or not checkpoint.with_suffix('.json').is_file():
            raise FileNotFoundError(checkpoint)
        nodes[node] = checkpoint
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               HF_HUB_CACHE=str(SRC / 'vocos-hf/hub'),
               PYTHONPATH=':'.join(map(str, (ROOT / '实验/扩量短训-001/packages', SRC, PRIOR))))
    extra = ('--protocol', str(PROTOCOL), '--protocol-sha256', PROTOCOL_SHA)
    with ThreadPoolExecutor(max_workers=len(nodes)) as executor:
        def evaluate(node, ck):
            lag = run('measure_delta.py', f'lag-{node}', ck, window['expiry'], (), env)
            score = run('score_delta.py', f'score-{node}', ck, window['expiry'], extra, env)
            return lag and score

        jobs = [executor.submit(evaluate, node, ck) for node, ck in nodes.items()]
        return 0 if all([job.result() for job in jobs]) else 1


if __name__ == '__main__':
    raise SystemExit(main())
