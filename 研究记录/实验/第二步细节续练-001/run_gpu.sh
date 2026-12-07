#!/usr/bin/env bash
set -euo pipefail
GPU=${1:?gpu uuid required}
shift
cd /data/wsl/语音信息合成
exec docker run --rm --pull=never --network none --read-only --user 1010:1010 --cpus=8 --memory=24g \
  --tmpfs /tmp:rw,nosuid,nodev,mode=1777,size=2048m \
  -e HOME=/tmp -e LOGNAME=wsl -e USER=wsl -e TORCH_HOME=/tmp/torch -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_CACHE=/data/wsl/语音信息合成/程序/SIP-VoiceClone/vocos-hf/hub \
  -e PYTHONPATH=/data/wsl/语音信息合成/实验/扩量短训-001/packages:/data/wsl/语音信息合成/程序/SIP-VoiceClone:/data/wsl/语音信息合成/程序/UCAS-Speech-Dataset:/tf4:/gpu-site \
  --gpus device="$GPU" -e CUDA_VISIBLE_DEVICES=0 \
  -v /data/wsl/语音信息合成/程序/SIP-VoiceClone:/data/wsl/语音信息合成/程序/SIP-VoiceClone:ro \
  -v /data/wsl/语音信息合成/程序/UCAS-Speech-Dataset:/data/wsl/语音信息合成/程序/UCAS-Speech-Dataset:ro \
  -v /data/wsl/语音信息合成/实验/扩量短训-001/packages:/data/wsl/语音信息合成/实验/扩量短训-001/packages:ro \
  -v /data/wsl/语音信息合成/模型:/data/wsl/语音信息合成/模型:ro \
  -v /data/wsl/语音信息合成/实验/层与还原对照-001:/data/wsl/语音信息合成/实验/层与还原对照-001:ro \
  -v /data/wsl/语音信息合成/实验/整句续练对照-001:/data/wsl/语音信息合成/实验/整句续练对照-001:ro \
  -v /data/wsl/语音信息合成/实验/按字生成-T22-001:/data/wsl/语音信息合成/实验/按字生成-T22-001:ro \
  -v /data/wsl/语音信息合成/实验/新二续练-T23-001:/data/wsl/语音信息合成/实验/新二续练-T23-001:ro \
  -v /data/wsl/语音信息合成/实验/按字对齐-T22-7f3aC9-provenance:/data/wsl/语音信息合成/实验/按字对齐-T22-7f3aC9-provenance:ro \
  -v /data/wsl/语音信息合成/实验/第二步文字接续-PoBen5:/data/wsl/语音信息合成/实验/第二步文字接续-PoBen5:ro \
  -v /data/wsl/语音信息合成/实验/第二步开发试跑-YxdwIB:/data/wsl/语音信息合成/实验/第二步开发试跑-YxdwIB:ro \
  -v /data/wsl/语音信息合成/实验/第二步四路对照-001:/data/wsl/语音信息合成/实验/第二步四路对照-001:ro \
  -v /data/wsl/语音信息合成/实验/第二步细节续练-001:/data/wsl/语音信息合成/实验/第二步细节续练-001:rw \
  -v /data/wsl/语音信息合成/实验/训练数据扩量-001/gpu-runtime/site4:/tf4:ro \
  -v /data/wsl/语音信息合成/实验/训练数据扩量-001/gpu-runtime/site3:/gpu-site:ro \
  --entrypoint bash sha256:647d7bb04632b49ff12a9716856f087cfb8171f4f42d9d11f8f06b5c1c3399b4 -c "$*"
