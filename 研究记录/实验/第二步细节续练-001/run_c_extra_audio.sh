#!/usr/bin/env bash
set -u
BASE=/data/wsl/语音信息合成/实验/第二步细节续练-001
CODE=$BASE/code
DATA=/data/wsl/语音信息合成/实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt
CPU=/data/wsl/语音信息合成/runtime/voicedata-cpu/venv/bin/python
run_one() {
  local name=$1 gpu=$2 ckpt=$3 label=$4
  local out=$BASE/audio-$name
  bash "$CODE/run_gpu.sh" "$gpu" "cd $CODE && python3 -B -u eval_audio.py \
    --checkpoint $ckpt --cache $DATA --out $out --label '$label' --device cuda --skip-speaker" \
    >"$BASE/$name-audio.log" 2>&1
  local code=$?
  echo "$name eval_audio_exit:$code"
  if [ "$code" -eq 0 ]; then
    CUDA_VISIBLE_DEVICES= "$CPU" -B -u "$CODE/finalize_eval.py" --out "$out" >"$BASE/$name-finalize.log" 2>&1
    echo "$name finalize_exit:$?"
  fi
}
run_one c7b4k GPU-1897a611-30cf-5c71-2499-ad01d8271bfb "$BASE/c7-bd/run/text-04000.pt" "C-Bd 满秩direct 4k" &
run_one c6b4k GPU-d13a1095-7f4c-fe09-3afa-97d0b46cb8e4 "$BASE/c6-bd/run/text-04000.pt" "C-Bd 满秩direct 4k" &
wait
echo ALL_DONE
