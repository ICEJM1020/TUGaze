# TUGaze

Uncertainty-aware temporal probabilistic framework for 2D appearance-based gaze
estimation (Stage 1-4). See `Docs/TempProbGaze_Code_Framework_Stage1_to_Stage4.md`
for the full architecture.

## Setup

```bash
conda activate gaze           # /home/zxc/miniconda/envs/gaze
pip install -e .              # installs the src/tugaze package (hydra-core optional)
pytest tests/                 # 23 invariant tests (spd2d, coords, regimes, degradations, heads, e2e)
```

## Layout

- `src/tugaze/core/` — `distributions.py` (GazeDistribution, §3.1), `coords.py`,
  `regimes.py` (I-VT + onset/landing + post-degradation masks), `cache_io.py`
  (HDF5 sequence cache, §3.2), `run_utils.py`
- `src/tugaze/math/` — `spd2d.py`, `scoring_rules.py`, `calibration_metrics.py`
- `src/tugaze/data/` — `eyediap.py` (GazeHub normalization, depth→RGB extrinsics,
  official screen calibration), `eve.py` (official normalized videos + h5),
  `lund2013.py`, `degradations.py` (label-preserving, blink-calibrated),
  `cached_frames_ds.py` (training dataset over the frame cache)
- `src/tugaze/stage1/` — `backbones.py` (dual-stream ResNet-18), `heads.py`
  (Det / HeteroscedasticGaussian2D / TIP2024LatentParticle), `losses.py`
  (NLL, β-NLL, PNMSE full-logvar, EDS triplet, prior-KL), `uncertainty_wrappers.py`
- `src/tugaze/engine/stage1_trainer.py` — AMP trainer with covariance warm-up
- `src/tugaze/eval/evaluator.py` — regime-stratified + subject-level paired tests
- `splits/` — locked subject-disjoint splits (`00_make_splits.py`)
- `configs/experiments/` — Phase 1.2 experiment matrix

## Data prep (Phase 1.1, done)

```bash
python scripts/00_make_splits.py                 # locked splits JSON
python scripts/01_prep_eyediap.py --workers 16   # -> /home/zxc/Workspace/Data/GazeEst/processed/eyediap
python scripts/01b_blink_stats_eve.py            # calibrate degradation to EVE blinks
python scripts/01c_data_report.py                # stats + QC grids -> runs/data_report/
python scripts/01d_prep_eve_shards.py --subjects train01 --camera basler   # EVE shards (on demand)
```

## Phase 1.2 training / evaluation (EYEDIAP, 4-fold)

```bash
bash scripts/run_phase12.sh "0 1 2 3"      # trains + evals all 4 variants, all folds
# or individually:
python scripts/02_train_stage1.py --config configs/experiments/s1_gauss.yaml --fold 0 --seed 0
python scripts/03_eval_stage1.py   --config configs/experiments/s1_gauss.yaml --fold 0
python scripts/03_eval_stage1.py   --config configs/experiments/s1_epi_mcdropout.yaml --fold 0 \
    --mcdropout-of runs/s1_epi/fold0/seed0/ckpt/best.pt
python scripts/04_compare_stage1.py --eval-dirs runs/s1_det runs/s1_gauss runs/s1_tip24 runs/s1_epi
```

## Lund2013 pilot

```bash
python probes/lund_learned_prior.py \
  /home/zxc/Workspace/Data/GazeEst/EyeMovementDetectorEvaluation/annotated_data
```
(archived results: `probes/lund_pilot_results.txt`)
