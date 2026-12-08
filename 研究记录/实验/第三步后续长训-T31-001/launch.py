#!/usr/bin/env python3
"""Launch bounded offline jobs with at most the two fixed experiment GPUs."""
import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT=Path('/data/wsl/语音信息合成')
HERE=Path(__file__).resolve().parent
CODE=ROOT/'程序/SIP-VoiceClone'
RUNTIME=ROOT/'实验/训练数据扩量-001/gpu-runtime'
IMAGE='sha256:647d7bb04632b49ff12a9716856f087cfb8171f4f42d9d11f8f06b5c1c3399b4'
DEADLINE=1796654400  # 2026-12-07 22:40:00 +08:00; checked before each run.
GPUS=('GPU-9c8fd2bb-84b0-a479-e519-07ebba5adb81','GPU-8c3d5277-5254-929e-4fbc-21e3c8ddbe80','GPU-373db5f8-5212-aa60-14c4-2548fbb5c139','GPU-1897a611-30cf-5c71-2499-ad01d8271bfb')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--gpu',type=int,choices=(0,1,2,3))
    p.add_argument('--seconds',type=int,default=3600)
    p.add_argument('args',nargs=argparse.REMAINDER)
    p.add_argument('--script',default='experiment.py')
    a=p.parse_args()
    hard_end = min(DEADLINE - 20, time.time() + a.seconds)
    remaining = int(hard_end - time.time())
    if remaining <= 60:
        raise SystemExit('Absolute deadline passed')
    command=['docker','run','--rm','--name','voice-t29-'+a.name,'--pull=never','--network','none',
             '--read-only','--user','1010:1010','--cpus=8',
             '--tmpfs','/tmp:rw,nosuid,nodev,mode=1777',
             '-e','LOGNAME=wsl','-e','OMP_NUM_THREADS=2','-e','OPENBLAS_NUM_THREADS=2','-e','MKL_NUM_THREADS=2',
             '-e','HF_HUB_OFFLINE=1','-e','TRANSFORMERS_OFFLINE=1',
             '-e','HF_HUB_CACHE='+str(CODE/'vocos-hf/hub'),
             '-e',f'PYTHONPATH={ROOT}/实验/扩量短训-001/packages:{CODE}:/tf4:/gpu-site',
             '-v',f'{ROOT}:{ROOT}:ro','-v',f'{RUNTIME}/site4:/tf4:ro','-v',f'{RUNTIME}/site3:/gpu-site:ro',
             '-v',f'{HERE}:{HERE}:rw','-w',str(HERE)]
    if a.gpu is not None:
        uuid=GPUS[a.gpu]
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits','-i',uuid],text=True)
        used,util=map(int,raw.strip().split(','))
        running=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
        if used>16 or util>0 or uuid in running:
            raise SystemExit('Selected GPU is not idle')
        command += ['--gpus','device='+uuid,'-e','CUDA_VISIBLE_DEVICES=0']
    else:
        command += ['-e','CUDA_VISIBLE_DEVICES=']
    args=a.args[1:] if a.args and a.args[0]=='--' else a.args
    remaining = int(hard_end - time.time())
    script = str(HERE/a.script)
    command += ['--entrypoint','/usr/bin/timeout',IMAGE,'--signal=TERM','--kill-after=5s',str(remaining)+'s',
                'python3','-B','-u',script,*args]
    if a.script == 'experiment.py':
        command += ['--deadline',str(hard_end - 30)]
    started=time.time()
    (HERE/'launches').mkdir(exist_ok=True)
    destination=HERE/'launches'/(a.name+'.json')
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps({'command':command,'started':started,'deadline':DEADLINE},indent=2)+'\n')
    with (HERE/'launches'/(a.name+'.log')).open('x', buffering=1) as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            print(line, end='', flush=True)
        code = process.wait()
    destination.write_text(json.dumps({'command':command,'started':started,'finished':time.time(),
                                       'exit_code':code,'deadline':DEADLINE},indent=2)+'\n')
    raise SystemExit(code)


if __name__=='__main__':
    main()
