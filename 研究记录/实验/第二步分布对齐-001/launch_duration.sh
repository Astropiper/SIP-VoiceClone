#!/usr/bin/env bash
set -euo pipefail
GPU=${1:?gpu index required}
shift
ROOT=/data/wsl/语音信息合成
EXP="$ROOT/实验/第二步时长续训-T32-001"
DEADLINE=${T32_DEADLINE:-$(( $(date +%s) + 3600 ))}
NAME="t32-$(date +%s)-$$"
cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM
docker run --rm --name "$NAME" --pull=never --network none --read-only --user 1010:1010 \
  --cpus=8 --memory=32g \
  --tmpfs /tmp:rw,nosuid,nodev,mode=1777,size=4096m \
  -e HOME=/tmp -e LOGNAME=wsl -e USER=wsl -e TORCH_HOME=/tmp/torch \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e T32_DEADLINE="$DEADLINE" -e T32_EXP="$EXP" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 \
  -e HF_HUB_CACHE="$ROOT/程序/SIP-VoiceClone/vocos-hf/hub" \
  -e PYTHONPATH="$ROOT/实验/扩量短训-001/packages:$ROOT/程序/SIP-VoiceClone:$ROOT/程序/UCAS-Speech-Dataset:$ROOT/实验/第二步开发试跑-YxdwIB:/tf4:/gpu-site" \
  --gpus device="$GPU" -e CUDA_VISIBLE_DEVICES=0 \
  -v "$ROOT/程序/SIP-VoiceClone:$ROOT/程序/SIP-VoiceClone:ro" \
  -v "$ROOT/程序/UCAS-Speech-Dataset:$ROOT/程序/UCAS-Speech-Dataset:ro" \
  -v "$ROOT/实验/扩量短训-001/packages:$ROOT/实验/扩量短训-001/packages:ro" \
  -v "$ROOT/模型:$ROOT/模型:ro" \
  -v "$ROOT/实验/层与还原对照-001:$ROOT/实验/层与还原对照-001:ro" \
  -v "$ROOT/实验/整句续练对照-001:$ROOT/实验/整句续练对照-001:ro" \
  -v "$ROOT/实验/按字生成-T22-001:$ROOT/实验/按字生成-T22-001:ro" \
  -v "$ROOT/实验/新二续练-T23-001:$ROOT/实验/新二续练-T23-001:ro" \
  -v "$ROOT/实验/第二步细节续练-001:$ROOT/实验/第二步细节续练-001:ro" \
  -v "$ROOT/实验/第二步文字接续-PoBen5:$ROOT/实验/第二步文字接续-PoBen5:ro" \
  -v "$ROOT/实验/第二步开发试跑-YxdwIB:$ROOT/实验/第二步开发试跑-YxdwIB:ro" \
  -v "$ROOT/实验/第二步大数据探索-T28-001:$ROOT/实验/第二步大数据探索-T28-001:ro" \
  -v "$ROOT/实验/训练数据扩量-001/gpu-runtime/site4:/tf4:ro" \
  -v "$ROOT/实验/训练数据扩量-001/gpu-runtime/site3:/gpu-site:ro" \
  -v "$ROOT/实验/全库训练数据-001:$ROOT/实验/全库训练数据-001:ro" \
  -v "$EXP:$EXP:rw" \
  --entrypoint bash sha256:647d7bb04632b49ff12a9716856f087cfb8171f4f42d9d11f8f06b5c1c3399b4 \
  -c 'cd "$T32_EXP"; remaining=$((T32_DEADLINE-$(date +%s))); if [ "$remaining" -le 0 ]; then echo deadline_exceeded >&2; exit 124; fi; exec timeout --signal=TERM --kill-after=20s "$remaining" "$@"' _ "$@"
