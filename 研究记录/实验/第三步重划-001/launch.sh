#!/usr/bin/env bash
set -euo pipefail
umask 077

p=/data/wsl/语音信息合成
e=$p/实验/第三步重划-001
code=$p/程序/SIP-VoiceClone
image=sha256:647d7bb04632b49ff12a9716856f087cfb8171f4f42d9d11f8f06b5c1c3399b4
runtime=$p/实验/训练数据扩量-001/gpu-runtime

base=(--pull=never --network none --read-only --user 1010:1010 --cpus=8
      --tmpfs /tmp:rw,nosuid,nodev,mode=1777
      -e LOGNAME=wsl -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e MKL_NUM_THREADS=2
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
      -e HF_HUB_CACHE="$code/vocos-hf/hub"
      -e PYTHONPATH="$p/实验/扩量短训-001/packages:$code:/tf4:/gpu-site"
      -v "$p:$p:ro" -v "$runtime/site4:/tf4:ro" -v "$runtime/site3:/gpu-site:ro" -v "$e:$e:rw"
      -w "$code")

gpu_uuid() {
  local index=$1
  nvidia-smi -L | sed -n "$((index + 1))s/.*UUID: \(GPU-[^)]*\).*/\1/p"
}

run_settings() {
  case "$1" in
    full)
      echo "27540 1000 250 full-valid-select" ;;
    1h)
      echo "657 50 10 1h-valid" ;;
    0.5h)
      echo "375 25 10 0.5h-valid" ;;
    *) echo "unknown run $1" >&2; exit 2 ;;
  esac
}

case "${1:?mode}" in
  preflight)
    docker run --rm "${base[@]}" --entrypoint python3 "$image" -B -u "$e/preflight.py"
    ;;
  train)
    run=${2:?run}
    gpu=${3:?gpu index}
    uuid=$(gpu_uuid "$gpu")
    [[ -n $uuid ]]
    read -r updates eval_every log_every valid_name < <(run_settings "$run")
    out="$e/runs/$run/model"
    test ! -e "$out"
    read -r used processes < <(nvidia-smi -q -x -i "$uuid" | python3 -c 'import sys, xml.etree.ElementTree as ET; d=ET.parse(sys.stdin).find("gpu"); print(d.findtext("fb_memory_usage/used").split()[0], len(d.findall("processes/process_info")))')
    [[ $processes == 0 && $used -le 16 ]]
    mkdir -p "$e/runs/$run"
    timeout_s=2700
    [[ $run == full ]] || timeout_s=600
    docker run -d --name "voice-split-$run" "${base[@]}" \
      --label owner=wsl --label project=voice --label run="split-$run" \
      --gpus "device=$uuid" -e CUDA_VISIBLE_DEVICES=0 \
      --entrypoint /usr/bin/timeout "$image" --signal=TERM --kill-after=10s "${timeout_s}s" \
      python3 -B -u -m tts train-mel \
      --device cuda:0 \
      --train-manifest "$e/split/$run-train.jsonl" \
      --valid-manifest "$e/split/$valid_name.jsonl" \
      --output-dir "$out" \
      --model-config "$code/configs/model_config.json" \
      --hubert-model-dir "$p/模型/chinese-hubert-base-fce03754" \
      --updates "$updates" --batch-size 2 --accumulate 1 --lr 0.0002 --weight-decay 0.01 \
      --seed 0 --workers 0 --log-every "$log_every" --eval-every "$eval_every" --no-plot
    echo "started voice-split-$run on GPU $gpu ($uuid), updates=$updates"
    ;;
  render)
    run=${2:?run}
    gpu=${3:-0}
    shift 3
    uuid=$(gpu_uuid "$gpu")
    docker run --rm --name "voice-split-render-${run//[^a-zA-Z0-9_.-]/_}" "${base[@]}" \
      --gpus "device=$uuid" -e CUDA_VISIBLE_DEVICES=0 \
      --entrypoint python3 "$image" -B -u "$e/render.py" --run "$run" --device cuda:0 "$@"
    ;;
  *)
    exit 2
    ;;
esac
