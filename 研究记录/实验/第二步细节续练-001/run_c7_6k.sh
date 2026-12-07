#!/usr/bin/env bash
set -u
BASE=/data/wsl/语音信息合成/实验/第二步细节续练-001
CODE=$BASE/code
DATA=/data/wsl/语音信息合成/实验/新二续练-T23-001/扩量覆盖数据-001/expanded.pt
INIT_B=$BASE/flow-12k/text-02000.pt
mkdir -p "$BASE/c7-bd-6k"
bash "$CODE/run_gpu.sh" GPU-9c8fd2bb-84b0-a479-e519-07ebba5adb81 "cd $CODE && python3 -B -u train_fullrank_direct.py \
  --data $DATA --init $INIT_B --out $BASE/c7-bd-6k/run --steps 2000 --lr 5e-5 --delta 2.0 --var 0.3 \
  --seed 27010 --save-every 1000 --seconds 3600 --device cuda --resume $BASE/c7-bd/run/text-04000.pt" \
  >"$BASE/c7-bd-6k/train.log" 2>&1
echo "train_exit:$?"
bash "$CODE/run_gpu.sh" GPU-9c8fd2bb-84b0-a479-e519-07ebba5adb81 "cd $CODE && python3 -B -u eval_features.py \
  --checkpoint $BASE/c7-bd-6k/run/text-02000.pt --cache $DATA --out $BASE/c7-bd-6k/run/features-6000.json --device cuda" \
  >"$BASE/c7-bd-6k/eval.log" 2>&1
echo "eval_exit:$?"
