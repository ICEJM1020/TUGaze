#!/usr/bin/env bash
# Phase 1.2: train + eval all four Stage 1 variants on all 4 folds.
# Usage: bash scripts/run_phase12.sh [folds, e.g. "0 1 2 3"]  (GPU 0 by default; set CUDA_VISIBLE_DEVICES)

export CUDA_VISIBLE_DEVICES=1

set -euo pipefail
PY=/home/zxc/miniconda/envs/gaze/bin/python
FOLDS=${1:-"0 1 2 3"}

for F in $FOLDS; do
  for EXP in s1_det s1_gauss s1_tip24 s1_epi_mcdropout; do
    $PY scripts/02_train_stage1.py --config configs/experiments/$EXP.yaml --fold $F --seed 0
  done
  $PY scripts/03_eval_stage1.py --config configs/experiments/s1_det.yaml   --fold $F
  $PY scripts/03_eval_stage1.py --config configs/experiments/s1_gauss.yaml --fold $F
  $PY scripts/03_eval_stage1.py --config configs/experiments/s1_tip24.yaml --fold $F
  $PY scripts/03_eval_stage1.py --config configs/experiments/s1_epi_mcdropout.yaml --fold $F \
      --mcdropout-of runs/s1_epi/fold$F/seed0/ckpt/best.pt
done
$PY scripts/04_compare_stage1.py --eval-dirs runs/s1_det runs/s1_gauss runs/s1_tip24 runs/s1_epi \
    --out runs/phase12_comparison.json
