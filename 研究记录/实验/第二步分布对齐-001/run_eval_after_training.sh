#!/usr/bin/env bash
set -euo pipefail
cd /data/wsl/语音信息合成/实验/第二步分布对齐-T32-001
PY=/data/wsl/语音信息合成/runtime/voicedata-cpu/venv/bin/python
export PYTHONPATH=/data/wsl/语音信息合成/实验/扩量短训-001/packages
export CUDA_VISIBLE_DEVICES=""
for i in $(seq 1 120); do
  if [ -f ../第二步时长续训-T32-001/runs/armA-dur03/text-04000.pt ] && \
     [ -f ../第二步时长续训-T32-001/runs/armB-total02/text-04000.pt ]; then
    break
  fi
  sleep 20
done
if [ ! -f ../第二步时长续训-T32-001/runs/armA-dur03/text-04000.pt ] || \
   [ ! -f ../第二步时长续训-T32-001/runs/armB-total02/text-04000.pt ]; then
  echo "training checkpoints not ready" > eval-duration.error
  exit 1
fi
sleep 5
rm -rf eval-duration
$PY -B render_vocoder_compare.py \
  --model "parent=../第二步大数据探索-T28-001/runs/expanded-12000/text-12000.pt:../第二步大数据探索-T28-001/prepared/data/expanded.pt" \
  --model "A2k=../第二步时长续训-T32-001/runs/armA-dur03/text-02000.pt:../第二步大数据探索-T28-001/prepared/data/expanded.pt" \
  --model "A4k=../第二步时长续训-T32-001/runs/armA-dur03/text-04000.pt:../第二步大数据探索-T28-001/prepared/data/expanded.pt" \
  --model "B2k=../第二步时长续训-T32-001/runs/armB-total02/text-02000.pt:../第二步大数据探索-T28-001/prepared/data/expanded.pt" \
  --model "B4k=../第二步时长续训-T32-001/runs/armB-total02/text-04000.pt:../第二步大数据探索-T28-001/prepared/data/expanded.pt" \
  --decoder "final=../第三步扩量长训-T29-001/runs/final-v1/best.pt" \
  --out eval-duration > logs/eval-duration.log 2>&1
$PY -B asr_compare.py --audio-dir eval-duration/audio \
  --pairs "parent-final=parent-final.wav" \
  --pairs "A2k-final=A2k-final.wav" \
  --pairs "A4k-final=A4k-final.wav" \
  --pairs "B2k-final=B2k-final.wav" \
  --pairs "B4k-final=B4k-final.wav" \
  --out eval-duration/asr-duration.json >> logs/eval-duration.log 2>&1
$PY -B analyze_duration.py eval-duration >> logs/eval-duration.log 2>&1
echo DONE >> logs/eval-duration.log
