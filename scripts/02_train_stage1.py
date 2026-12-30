"""Stage 1 training entry: one subject-disjoint fold (EYEDIAP) or the official
train/val protocol (EVE), one head/backbone variant.

Usage:
  python scripts/02_train_stage1.py --config configs/experiments/s1_gauss.yaml --fold 0
  python scripts/02_train_stage1.py --config configs/experiments/eve/s1_gauss_eve.yaml --subjects-frac 0.2
"""
import argparse
import json
import math
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from tugaze.data.cached_frames_ds import FrameCacheDataset, files_for_subjects
from tugaze.engine.stage1_trainer import Stage1Trainer
from tugaze.stage1.model import Stage1Model

ROOT = Path(__file__).resolve().parent.parent


def resolve_subjects(splits: dict, fold: int, oof: bool = False):
    """EYEDIAP: 4-fold CV (last train subject -> early-stop val).
    EVE: official train/val/test; with oof=True, the train-pool 4-fold OOF."""
    if "folds" in splits:
        f = splits["folds"][fold]
        train, test = f["train_subjects"], f["test_subjects"]
        return train[:-1], [train[-1]], test
    if oof:
        f = splits["oof_folds"][fold]
        train, test = f["train_subjects"], f["test_subjects"]
        return train[:-1], [train[-1]], test
    return splits["splits"]["train"], splits["splits"]["val"], splits["splits"]["test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--subjects-frac", type=float, default=1.0,
                    help="use a prefix subset of train subjects (EVE 20%% quick pass)")
    ap.add_argument("--oof", action="store_true",
                    help="EVE: train the train-pool OOF fold model (use with --fold k)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    torch.manual_seed(args.seed)

    splits = json.loads((ROOT / "splits" / f"{cfg['dataset']['name']}_splits.json").read_text())
    train_subj, val_subj, test_subj = resolve_subjects(splits, args.fold, args.oof)
    if args.subjects_frac < 1.0:
        train_subj = train_subj[: max(1, math.ceil(len(train_subj) * args.subjects_frac))]

    cache_root = cfg["dataset"]["cache_root"]
    stride = cfg["dataset"].get("frame_stride", 0)          # 0 = no downsampling
    degrade_prob = cfg["train"].get("degrade_prob", 0.0)    # Level-2 degradation aug
    train_ds = FrameCacheDataset(files_for_subjects(cache_root, train_subj),
                                 augment=True, seed=args.seed, frame_stride=stride,
                                 degrade_prob=degrade_prob)
    val_ds = FrameCacheDataset(files_for_subjects(cache_root, val_subj))
    print(f"fold {args.fold}: train {len(train_subj)} subj / {len(train_ds)} frames "
          f"(stride={stride or 1}, degrade_prob={degrade_prob}), "
          f"val {val_subj} / {len(val_ds)} frames, test (held out) {test_subj}")

    tcfg = cfg["train"]
    run_dir = Path(args.run_dir or cfg["run_dir"]) / \
        (f"oof{args.fold}" if args.oof else f"fold{args.fold}") / f"seed{args.seed}"
    cfg["run_dir"] = str(run_dir)
    (run_dir).mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    (run_dir / "split.json").write_text(json.dumps(
        {"train": train_subj, "val": val_subj, "test": test_subj}))

    loaders = [DataLoader(ds, batch_size=tcfg["batch_size"], shuffle=sh,
                          num_workers=tcfg.get("num_workers", 8), pin_memory=True,
                          drop_last=sh, persistent_workers=tcfg.get("num_workers", 8) > 0)
               for ds, sh in ((train_ds, True), (val_ds, False))]

    mcfg = cfg["model"]
    model = Stage1Model(head=mcfg["head"], feat_dim=mcfg.get("feat_dim", 256),
                        pretrained=mcfg.get("pretrained", True),
                        head_geom_dim=mcfg.get("head_geom_dim", 12),
                        dropout=mcfg.get("dropout", 0.0),
                        backbone=mcfg.get("backbone", "resnet18"),
                        head_kwargs=mcfg.get("head_kwargs"),
                        num_particles=mcfg.get("num_particles", 32))
    trainer = Stage1Trainer(model, cfg, device="cuda")
    best = trainer.fit(*loaders)
    print(f"best val criterion: {best:.4f}  (run_dir: {run_dir})")


if __name__ == "__main__":
    main()
