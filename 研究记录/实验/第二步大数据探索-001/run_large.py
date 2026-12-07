#!/usr/bin/env python3
"""Run paired expansion observations under one hard wall-clock deadline."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from decide_large import compare, read_summary  # noqa: E402


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def run(command, log, deadline):
    log.parent.mkdir(parents=True, exist_ok=True)
    remaining = deadline - time.time()
    if remaining <= 5:
        return {'returncode': None, 'status': 'deadline', 'command': command, 'seconds': 0}
    started = time.time()
    with log.open('xb') as stream:
        stream.write((' '.join(command) + '\n').encode())
        stream.flush()
        try:
            done = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=remaining, check=False)
            code, status = done.returncode, 'exited'
        except subprocess.TimeoutExpired:
            code, status = None, 'deadline'
    return {'returncode': code, 'status': status, 'command': command, 'seconds': time.time() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--init', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--gpu', nargs=2, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--steps', type=int, default=36000)
    parser.add_argument('--interval', type=int, default=6000)
    parser.add_argument('--seconds', type=float, default=4200)
    parser.add_argument('--score-python', default='/data/wsl/语音信息合成/runtime/voicedata-cpu/venv/bin/python')
    parser.add_argument('--score-device', default='cpu')
    parser.add_argument('--min-rounds', type=int, default=2)
    args = parser.parse_args()
    if args.gpu[0] == args.gpu[1]:
        parser.error('distinct GPUs required')
    root = args.root.resolve(strict=True)
    code = root / 'code'
    data = {arm: root / 'data' / f'{arm}.pt' for arm in ('control', 'expanded')}
    for path in (*data.values(), args.init, code / 'train_large.py', code / 'score_large.py', code / 'launch_gpu.sh'):
        if not path.is_file():
            raise ValueError(f'missing prerequisite: {path}')
    baseline = read_summary(args.baseline)
    experiment = {'status': 'running', 'started_epoch': time.time(), 'deadline_epoch': args.deadline,
                  'gpu': args.gpu, 'baseline': str(args.baseline), 'rounds': []}
    record = root / 'experiment.json'
    write_json(record, experiment)
    resume = {'control': None, 'expanded': None}
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for step in range(args.interval, args.steps + 1, args.interval):
                if time.time() > args.deadline - 240:
                    experiment['status'] = 'deadline_stop'
                    break
                outcomes = {}
                checkpoints = {}
                futures = {}
                for arm, gpu in zip(('control', 'expanded'), args.gpu):
                    out = root / 'runs' / f'{arm}-{step:05d}'
                    out.parent.mkdir(mode=0o700, exist_ok=True)
                    command = ['bash', str(code / 'launch_gpu.sh'), gpu, 'python', '-B', '-u', str(code / 'train_large.py'),
                               '--data', str(data[arm]), '--init', str(args.init), '--out', str(out),
                               '--steps', str(args.steps), '--until', str(step), '--lr', '5e-5',
                               '--delta', '2.0', '--var', '.3', '--seed', '28001', '--device', 'cuda',
                               '--save-every', str(args.interval), '--seconds', str(args.seconds),
                               '--deadline', str(args.deadline - 120)]
                    if resume[arm] is not None:
                        command += ['--resume', str(resume[arm])]
                    futures[arm] = pool.submit(run, command, root / 'logs' / f'train-{arm}-{step:05d}.log', args.deadline)
                    checkpoints[arm] = out / f'text-{step:05d}.pt'
                for arm in futures:
                    outcomes[arm] = futures[arm].result()
                round_record = {'step': step, 'training': outcomes, 'checkpoints': {k: str(v) for k, v in checkpoints.items()}}
                experiment['rounds'].append(round_record)
                write_json(record, experiment)
                if any(item['returncode'] != 0 for item in outcomes.values()):
                    experiment['status'] = 'training_failed'
                    break
                if any(not path.is_file() for path in checkpoints.values()):
                    experiment['status'] = 'missing_checkpoint'
                    break
                for arm in resume:
                    resume[arm] = checkpoints[arm]

                score_paths, score_futures = {}, {}
                for arm, gpu in zip(('control', 'expanded'), args.gpu):
                    out = root / 'scores' / f'{arm}-{step:05d}'
                    out.parent.mkdir(mode=0o700, exist_ok=True)
                    score_paths[arm] = out
                    score_futures[arm] = pool.submit(
                        run,
                        [args.score_python, '-B', '-u', str(code / 'score_large.py'),
                         '--checkpoint', str(checkpoints[arm]), '--data', str(data[arm]),
                         '--out', str(out), '--device', args.score_device],
                        root / 'logs' / f'score-{arm}-{step:05d}.log', args.deadline)
                for arm in score_futures:
                    outcomes[arm] = score_futures[arm].result()
                round_record['scoring'] = outcomes
                write_json(record, experiment)
                if any(item['returncode'] != 0 for item in outcomes.values()):
                    experiment['status'] = 'scoring_failed'
                    break
                comparison = compare(baseline, read_summary(score_paths['control'] / 'summary.json'),
                                     read_summary(score_paths['expanded'] / 'summary.json'))
                round_record['comparison'] = comparison
                round_record['scores'] = {arm: str(path) for arm, path in score_paths.items()}
                print(json.dumps({'step': step, **comparison}, ensure_ascii=False), flush=True)
                write_json(record, experiment)
                recent = experiment['rounds'][-2:]
                if len(recent) >= 2 and not any(row.get('comparison', {}).get('main_gain') for row in recent):
                    experiment['status'] = 'stop_no_gain'
                    break
            else:
                experiment['status'] = 'max_steps_reached'
    except BaseException as error:
        experiment['status'] = 'failed'
        experiment['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        experiment['finished_epoch'] = time.time()
        experiment['seconds'] = experiment['finished_epoch'] - experiment['started_epoch']
        qualified = [row for row in experiment['rounds'] if row.get('comparison', {}).get('qualified')]
        retained = min(qualified, key=lambda row: (row['comparison']['short_edits'],
                                                   -row['comparison']['swap_pairs'], row['step'])) if qualified else None
        experiment['retained'] = retained
        experiment['retained_sha256'] = retained['comparison']['checkpoint_sha256'] if retained else baseline['checkpoint_sha256']
        write_json(record, experiment)
        print(json.dumps({'status': experiment['status'], 'seconds': experiment['seconds'],
                          'retained_sha256': experiment['retained_sha256']}, ensure_ascii=False), flush=True)
    return 0 if experiment['status'] in ('max_steps_reached', 'stop_no_gain', 'deadline_stop') else 1


if __name__ == '__main__':
    raise SystemExit(main())
