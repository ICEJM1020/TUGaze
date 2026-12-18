"""Stage 1 training entry: one subject-disjoint fold, one head variant.

Usage:
  python scripts/02_train_stage1.py --config configs/experiments/s1_gauss.yaml --fold 0
"""
import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from tugaze.data.cached_frames_ds import FrameCacheDataset, files_for_subjects
from tugaze.engine.stage1_trainer import Stage1Trainer
from tugaze.stage1.model import Stage1Model

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    torch.manual_seed(args.seed)

    splits = json.loads((ROOT / "splits" / f"{cfg['dataset']['name']}_splits.json").read_text())
    fold = splits["folds"][args.fold]
    train_subj, test_subj = fold["train_subjects"], fold["test_subjects"]
    val_subj = [train_subj[-1]]           # last train subject as early-stop val (never test)
    train_subj = train_subj[:-1]

    cache_root = cfg["dataset"]["cache_root"]
    stride = cfg["dataset"].get("frame_stride", 0)          # 0 = no downsampling
    train_ds = FrameCacheDataset(files_for_subjects(cache_root, train_subj),
                                 augment=True, seed=args.seed, frame_stride=stride)
    val_ds = FrameCacheDataset(files_for_subjects(cache_root, val_subj))
    print(f"fold {args.fold}: train {len(train_subj)} subj / {len(train_ds)} frames "
          f"(stride={stride or 1}), val {val_subj} / {len(val_ds)} frames, test (held out) {test_subj}")

    tcfg = cfg["train"]
    run_dir = Path(args.run_dir or cfg["run_dir"]) / f"fold{args.fold}" / f"seed{args.seed}"
    cfg["run_dir"] = str(run_dir)
    (run_dir).mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    (run_dir / "split.json").write_text(json.dumps(
        {"train": train_subj, "val": val_subj, "test": test_subj}))

    loaders = [DataLoader(ds, batch_size=tcfg["batch_size"], shuffle=sh,
                          num_workers=tcfg.get("num_workers", 8), pin_memory=True,
                          drop_last=sh, persistent_workers=tcfg.get("num_workers", 8) > 0)
               for ds, sh in ((train_ds, True), (val_ds, False))]

    model = Stage1Model(head=cfg["model"]["head"], feat_dim=cfg["model"].get("feat_dim", 512),
                        pretrained=cfg["model"].get("pretrained", True),
                        head_geom_dim=cfg["model"].get("head_geom_dim", 12),
                        dropout=cfg["model"].get("dropout", 0.0),
                        head_kwargs=cfg["model"].get("head_kwargs"),
                        num_particles=cfg["model"].get("num_particles", 32))
    trainer = Stage1Trainer(model, cfg, device="cuda")
    best = trainer.fit(*loaders)
    print(f"best val criterion: {best:.4f}  (run_dir: {run_dir})")


if __name__ == "__main__":
    main()
