#!/usr/bin/env bash
# Runs every experiment in sequence and evaluates each model.
# Logs: runs/logs/<name>.log
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p runs/logs

run() {  # run <name> <train args...>
  local name=$1; shift
  echo "=== $(date +%H:%M) training $name"
  $PY train.py --out "runs/$name" "$@" > "runs/logs/$name.log" 2>&1
  $PY evaluate.py --ckpt "runs/$name/best.pt" >> "runs/logs/$name.log" 2>&1
  grep -E "^Test|^Top-1|^Calorie" "runs/logs/$name.log"
}

# 1. Local Pakistani/Indian dishes (24 classes) - quick model for the website.
run effnet_desi --arch efficientnet_b0 --sources desi --epochs 6 --batch-size 32

# 2. Main experiment: 20 Food-101 classes, transfer learning vs from scratch.
run effnet_20  --arch efficientnet_b0 --num-classes 20 --max-train-per-class 400 --epochs 8 --batch-size 32
run scratch_20 --arch scratch         --num-classes 20 --max-train-per-class 400 --epochs 30 --lr 2e-3 --patience 8 --batch-size 32

# 3. Website model: Food-101 + local dishes (121 classes).
run effnet_all --arch efficientnet_b0 --sources food101,desi --max-train-per-class 250 --max-test-per-class 100 --epochs 6 --batch-size 32

# 4. Website model with Pakistani extras from data/custom (nihari, haleem, karahi, ...).
run effnet_pk --arch efficientnet_b0 --sources food101,desi,custom --balance --max-train-per-class 250 --max-test-per-class 100 --epochs 6 --batch-size 32

echo "=== $(date +%H:%M) all done"
