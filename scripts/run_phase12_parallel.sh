#!/usr/bin/env bash
# Phase 1.2 parallel runner: 16 train jobs (4 experiments x 4 folds) distributed
# across GPUs, then evals, then the pooled comparison table.
#
# Usage:
#   bash scripts/run_phase12_parallel.sh [GPUS] [JOBS_PER_GPU] [FOLDS]
# Examples:
#   bash scripts/run_phase12_parallel.sh "2" 3            # 3 concurrent on GPU 2
#   bash scripts/run_phase12_parallel.sh "0 1 2 3" 2      # 8 concurrent across all GPUs
set -uo pipefail
PY=/home/zxc/miniconda/envs/gaze/bin/python
GPUS=${1:-"2"}
JPG=${2:-3}
FOLDS=${3:-"0 1 2 3"}
read -ra GPU_ARR <<< "$GPUS"
NGPU=${#GPU_ARR[@]}
EVAL_GPU=${GPU_ARR[0]}   # evals are not pinned by the train loop, so pin them explicitly
LOG_DIR=${LOG_DIR:-runs}   # set per sweep (e.g. LOG_DIR=runs/stride10_logs) so logs of different sweeps don't overwrite each other

i=0
declare -a TRAIN_CMDS EVAL_CMDS
for F in $FOLDS; do
  for EXP in s1_det s1_gauss s1_tip24 s1_epi_mcdropout; do
    CFG=configs/experiments/$EXP.yaml
    RUN=$(awk '$1=="run_dir:"{print $2}' $CFG)/fold$F/seed0
    # resume: a finished run (metrics.jsonl has one line per epoch) is not retrained
    if [ "$(cat $RUN/metrics.jsonl 2>/dev/null | wc -l)" -ge "$(awk '$1=="epochs:"{print $2}' $CFG)" ]; then
      echo "skip finished: $EXP fold $F"
      continue
    fi
    GPU=${GPU_ARR[$((i % NGPU))]}
    TRAIN_CMDS+=("CUDA_VISIBLE_DEVICES=$GPU $PY scripts/02_train_stage1.py --config configs/experiments/$EXP.yaml --fold $F --seed 0 > $LOG_DIR/log_${EXP}_f$F.txt 2>&1")
    i=$((i+1))
  done
  EVAL_CMDS+=("CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY scripts/03_eval_stage1.py --config configs/experiments/s1_det.yaml --fold $F > $LOG_DIR/log_eval_det_f$F.txt 2>&1")
  EVAL_CMDS+=("CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY scripts/03_eval_stage1.py --config configs/experiments/s1_gauss.yaml --fold $F > $LOG_DIR/log_eval_gauss_f$F.txt 2>&1")
  EVAL_CMDS+=("CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY scripts/03_eval_stage1.py --config configs/experiments/s1_tip24.yaml --fold $F > $LOG_DIR/log_eval_tip24_f$F.txt 2>&1")
  EPI_RUN=$(awk '$1=="run_dir:"{print $2}' configs/experiments/s1_epi_mcdropout.yaml)
  EVAL_CMDS+=("CUDA_VISIBLE_DEVICES=$EVAL_GPU $PY scripts/03_eval_stage1.py --config configs/experiments/s1_epi_mcdropout.yaml --fold $F --mcdropout-of $EPI_RUN/fold$F/seed0/ckpt/best.pt > $LOG_DIR/log_eval_epi_f$F.txt 2>&1")
done

mkdir -p $LOG_DIR
P=$((NGPU * JPG))
echo "== ${#TRAIN_CMDS[@]} train jobs, $P concurrent (GPUs: $GPUS, $JPG/GPU) =="
printf '%s\n' "${TRAIN_CMDS[@]}" | xargs -P $P -I {} bash -c '{}'
echo "== train done (failures below, if any) =="
grep -l "Traceback" $LOG_DIR/log_s1_*.txt 2>/dev/null || echo "  no failures"

echo "== eval jobs =="
printf '%s\n' "${EVAL_CMDS[@]}" | xargs -P $P -I {} bash -c '{}'
echo "== eval done (failures below, if any) =="
grep -l "Traceback" $LOG_DIR/log_eval_*.txt 2>/dev/null || echo "  no failures"

EVAL_DIRS=$(for EXP in s1_det s1_gauss s1_tip24 s1_epi_mcdropout; do awk '$1=="run_dir:"{print $2}' configs/experiments/$EXP.yaml; done)
$PY scripts/04_compare_stage1.py --eval-dirs $EVAL_DIRS \
    --out $LOG_DIR/phase12_comparison.json
