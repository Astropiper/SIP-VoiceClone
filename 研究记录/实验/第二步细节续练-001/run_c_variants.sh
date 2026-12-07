#!/usr/bin/env bash
set -u
BASE=/data/wsl/语音信息合成/实验/第二步细节续练-001
CODE=$BASE/code
DATA=/data/wsl/语音信息合成/实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt
INIT_D=/data/wsl/语音信息合成/实验/新二续练-T23-001/coverage-expanded/text-06000.pt
INIT_A=$BASE/detail-2k/text-02000.pt
INIT_B=$BASE/flow-12k/text-02000.pt

run_variant() {
  local name=$1 gpu=$2 init=$3 lr=$4 delta=$5 var=$6 seed=$7
  local logdir=$BASE/$name
  local out=$logdir/run
  mkdir -p "$logdir"
  bash "$CODE/run_gpu.sh" "$gpu" "cd $CODE && python3 -B -u train_fullrank_direct.py \
    --data $DATA --init $init --out $out --steps 6000 --lr $lr --delta $delta --var $var \
    --seed $seed --save-every 1000 --seconds 3600 --device cuda" >"$logdir/train.log" 2>&1
  local train_exit=$?
  echo "$name train_exit:$train_exit"
  for step in 2000 4000 6000; do
    local ckpt=$out/text-$(printf %05d "$step").pt
    if [ -f "$ckpt" ]; then
      bash "$CODE/run_gpu.sh" "$gpu" "cd $CODE && python3 -B -u eval_features.py \
        --checkpoint $ckpt --cache $DATA --out $out/features-$step.json --device cuda" \
        >"$logdir/eval-$step.log" 2>&1
      echo "$name eval_$step exit:$?"
    else
      echo "$name eval_$step missing_checkpoint"
    fi
  done
}

run_variant c1-d GPU-d13a1095-7f4c-fe09-3afa-97d0b46cb8e4 "$INIT_D" 2e-4 0.5 0.1 27003 &
run_variant c2-a GPU-0b507659-9ddd-64ba-62d9-b89354f921bd "$INIT_A" 2e-4 0.5 0.1 27004 &
run_variant c3-b1 GPU-a89fc4f3-f45e-78de-025b-6a50cd6129d8 "$INIT_B" 1e-4 0.5 0.1 27005 &
run_variant c4-b2 GPU-6fa0dd0f-fbb4-e8c7-73c4-4d3cd469e383 "$INIT_B" 2e-4 0.5 0.1 27006 &
run_variant c5-b3 GPU-9c8fd2bb-84b0-a479-e519-07ebba5adb81 "$INIT_B" 5e-5 1.0 0.2 27007 &
wait
echo ALL_DONE
