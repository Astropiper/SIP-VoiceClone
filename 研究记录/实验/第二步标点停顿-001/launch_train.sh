#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?gpu index required}
STEPS=${2:-2000}
NAME=${3:-punct-2000}
ROOT=/data/wsl/语音信息合成
EXP=$ROOT/实验/第二步标点停顿-T34-001
T28=$ROOT/实验/第二步大数据探索-T28-001
IMAGE=sha256:647d7bb04632b49ff12a9716856f087cfb8171f4f42d9d11f8f06b5c1c3399b4
DOCKER_NAME="t34-$(date +%s)-$$"
cleanup() { docker rm -f "$DOCKER_NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM

docker run --rm --name "$DOCKER_NAME" --pull=never --network none --read-only --user 1010:1010 \
  --cpus=8 --memory=32g --tmpfs /tmp:rw,nosuid,nodev,mode=1777,size=4096m \
  -e HOME=/tmp -e LOGNAME=wsl -e USER=wsl -e TORCH_HOME=/tmp/torch \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 \
  -e HF_HUB_CACHE="$ROOT/程序/SIP-VoiceClone/vocos-hf/hub" \
  -e EXP="$EXP" -e T28="$T28" -e NAME="$NAME" -e STEPS="$STEPS" \
  -e PYTHONPATH="$EXP/code:$T28/code:$ROOT/程序/SIP-VoiceClone:/tf4:/gpu-site" \
  --gpus device="$GPU" -e CUDA_VISIBLE_DEVICES=0 \
  -v "$ROOT/程序/SIP-VoiceClone:$ROOT/程序/SIP-VoiceClone:ro" \
  -v "$ROOT/程序/UCAS-Speech-Dataset:$ROOT/程序/UCAS-Speech-Dataset:ro" \
  -v "$ROOT/模型:$ROOT/模型:ro" \
  -v "$ROOT/实验/第二步大数据探索-T28-001:$T28:ro" \
  -v "$ROOT/实验/第二步细节续练-001:$ROOT/实验/第二步细节续练-001:ro" \
  -v "$ROOT/实验/第二步开发试跑-YxdwIB:$ROOT/实验/第二步开发试跑-YxdwIB:ro" \
  -v "$ROOT/实验/训练数据扩量-001/gpu-runtime/site4:/tf4:ro" \
  -v "$ROOT/实验/训练数据扩量-001/gpu-runtime/site3:/gpu-site:ro" \
  -v "$EXP:$EXP:rw" \
  --entrypoint bash "$IMAGE" \
  -c 'cd "$EXP"; exec timeout --signal=TERM --kill-after=20s 1500s python "$T28/code/train_large.py" \
    --data "$EXP/prepared/punct/punct.pt" \
    --init "$T28/runs/expanded-12000/text-12000.pt" \
    --out "$EXP/runs/$NAME" \
    --steps "$STEPS" --save-every 500 --lr 5e-5 --seed 34001 \
    --seconds 1200 --device cuda'
