#!/usr/bin/env bash
set -u
BASE=/data/wsl/语音信息合成/实验/第二步细节续练-001
CODE=$BASE/code
DATA=/data/wsl/语音信息合成/实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt
INIT_B=$BASE/flow-12k/text-02000.pt
run_variant() {
  local name=$1 gpu=$2 lr=$3 delta=$4 var=$5 seed=$6
  local logdir=$BASE/$name out=$BASE/$name/run
  mkdir -p "$logdir"
  bash "$CODE/run_gpu.sh" "$gpu" "cd $CODE && python3 -B -u train_fullrank_direct.py \
    --data $DATA --init $INIT_B --out $out --steps 4000 --lr $lr --delta $delta --var $var \
    --seed $seed --save-every 1000 --seconds 3600 --device cuda" >"$logdir/train.log" 2>&1
  echo "$name train_exit:$?"
  for step in 2000 4000; do
    local ckpt=$out/text-$(printf %05d "$step").pt
    if [ -f "$ckpt" ]; then
      bash "$CODE/run_gpu.sh" "$gpu" "cd $CODE && python3 -B -u eval_features.py \
        --checkpoint $ckpt --cache $DATA --out $out/features-$step.json --device cuda" \
        >"$logdir/eval-$step.log" 2>&1
      echo "$name eval_$step exit:$?"
    fi
  done
}
run_variant c6-bd GPU-9c8fd2bb-84b0-a479-e519-07ebba5adb81 1e-4 3.0 0.5 27008 &
run_variant c7-bd GPU-8c3d5277-5254-929e-4fbc-21e3c8ddbe80 5e-5 2.0 0.3 27009 &
wait
echo ALL_DONE
