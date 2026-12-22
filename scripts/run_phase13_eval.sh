#!/usr/bin/env bash
# Phase 1.3: eval the Level-1/2/3 runs once their training (all 20 epochs) is finished.
# Usage: bash scripts/run_phase13_eval.sh [EXPS] [FOLDS]   (GPU 0 by default; set CUDA_VISIBLE_DEVICES)
# Blocks until each run's metrics.jsonl has `epochs` lines, so it can be started while training is still running.
set -uo pipefail
PY=/home/zxc/miniconda/envs/gaze/bin/python
EXPS=${1:-"s1_gauss_L1_beta s1_gauss_L3_rank"}
FOLDS=${2:-"0 1 2 3"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
LOG_DIR=${LOG_DIR:-runs/phase13_logs}

for EXP in $EXPS; do
  CFG=configs/experiments/$EXP.yaml
  RUN=$(awk '$1=="run_dir:"{print $2}' $CFG)
  EPOCHS=$(awk '$1=="epochs:"{print $2}' $CFG)
  for F in $FOLDS; do
    METRICS=$RUN/fold$F/seed0/metrics.jsonl
    # wait for training to finish (one metrics line per epoch) or die
    while [ "$(cat $METRICS 2>/dev/null | wc -l)" -lt "$EPOCHS" ]; do
      if ! pgrep -f "02_train_stage1.py --config $CFG --fold $F " > /dev/null; then
        echo "TRAIN FAILED: $EXP fold $F (no process, $(cat $METRICS 2>/dev/null | wc -l)/$EPOCHS epochs)"
        continue 2
      fi
      sleep 30
    done
    echo "eval $EXP fold $F ($(date +%H:%M:%S))"
    $PY scripts/03_eval_stage1.py --config $CFG --fold $F > $LOG_DIR/log_eval_${EXP}_f$F.txt 2>&1 \
      || echo "EVAL FAILED: $EXP fold $F"
  done
done
echo "all evals done ($(date +%H:%M:%S))"
grep -l "Traceback" $LOG_DIR/log_eval_*.txt 2>/dev/null || echo "no eval failures"
