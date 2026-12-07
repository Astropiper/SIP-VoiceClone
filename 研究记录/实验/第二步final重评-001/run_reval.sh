#!/usr/bin/env bash
set -uo pipefail

ROOT=/data/wsl/语音信息合成
EXP=$ROOT/实验/第二步final重评-001
T28=$ROOT/实验/第二步大数据探索-T28-001
PY=$ROOT/runtime/voicedata-cpu/venv/bin/python

export PYTHONPATH=$ROOT/实验/扩量短训-001/packages
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export TORCH_THREADS=6
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

mkdir -p "$EXP/logs" "$EXP/scores"
STATUS=$EXP/logs/status.txt
echo "START $(date -Is)" >> "$STATUS"

run_one() {
  local name=$1 ckpt=$2 data=$3
  if [ -f "$EXP/scores/$name/summary.json" ]; then
    echo "$name SKIP $(date -Is)" >> "$STATUS"
    return 0
  fi
  "$PY" -B "$EXP/score_final.py" \
    --checkpoint "$ckpt" \
    --data "$data" \
    --out "$EXP/scores/$name" \
    --device cpu > "$EXP/logs/$name.log" 2>&1
  local rc=$?
  echo "$name DONE $(date -Is) rc=$rc" >> "$STATUS"
  return $rc
}

run_one c7-final \
  "$ROOT/实验/第二步细节续练-001/c7-bd/run/text-04000.pt" \
  "$ROOT/实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt" &
run_one d-final \
  "$ROOT/实验/新二续练-T23-001/coverage-expanded/text-06000.pt" \
  "$ROOT/实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt" &
run_one control12k-final \
  "$T28/runs/control-12000/text-12000.pt" \
  "$T28/prepared/data/control.pt" &
run_one exp6-final \
  "$T28/runs/expanded-06000/text-06000.pt" \
  "$T28/prepared/data/expanded.pt" &
run_one exp12-final \
  "$T28/runs/expanded-12000/text-12000.pt" \
  "$T28/prepared/data/expanded.pt" &
wait

echo "ALL_DONE $(date -Is)" >> "$STATUS"
