"""Generate immutable subject-disjoint split files (framework doc §3.2 / §9.1).

- splits/eyediap_splits.json: 14 CS/DS subjects (excl. p12/p13 floating-target),
  subject-disjoint 4-fold CV (4/4/3/3).
- splits/eve_splits.json: official train/val/test from directory names, plus
  4-fold OOF partition inside the official train subject pool.

Deterministic (fixed seed); the JSONs are the locked source of truth.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "src"))
from tugaze.core.paths import data_path

EVE_ROOT = data_path("eve_raw")

# EYEDIAP: 16 participants; p12/p13 recorded floating-target sessions only.
EYEDIAP_2D_SCREEN_SUBJECTS = [f"p{i}" for i in range(1, 17) if i not in (12, 13)]
assert len(EYEDIAP_2D_SCREEN_SUBJECTS) == 14


def kfold_subjects(subjects, k, seed):
    """Deterministic subject-disjoint k-fold: returns list of dicts with
    train/test subject lists per fold."""
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(subjects))
    folds = np.array_split(perm, k)
    out = []
    for i in range(k):
        test = sorted(folds[i])
        train = sorted(s for j, f in enumerate(folds) if j != i for s in f)
        out.append({"fold_id": i, "train_subjects": train, "test_subjects": test})
    return out


def main():
    out_dir = ROOT / "splits"
    out_dir.mkdir(exist_ok=True)

    eyediap = {
        "dataset": "eyediap",
        "subjects": EYEDIAP_2D_SCREEN_SUBJECTS,
        "excluded": {"p12": "floating-target only", "p13": "floating-target only"},
        "protocol": "subject-disjoint 4-fold CV (4/4/3/3); OOF caches built inside each fold's train pool",
        "folds": kfold_subjects(EYEDIAP_2D_SCREEN_SUBJECTS, k=4, seed=2024),
    }
    (out_dir / "eyediap_splits.json").write_text(json.dumps(eyediap, indent=2))

    subjects = sorted(d.name for d in EVE_ROOT.iterdir()
                      if d.is_dir() and re.match(r"(train|val|test)\d+$", d.name))
    by_split = {s: sorted(d for d in subjects if d.startswith(s)) for s in ("train", "val", "test")}
    assert by_split["train"] and by_split["val"] and by_split["test"], "EVE official splits not found"
    eve = {
        "dataset": "eve",
        "protocol": "official train/val/test (no LSSO/LOSO); 4-fold OOF inside official train pool",
        "splits": by_split,
        "oof_folds": kfold_subjects(by_split["train"], k=4, seed=2024),
    }
    (out_dir / "eve_splits.json").write_text(json.dumps(eve, indent=2))
    print(f"eyediap: {len(eyediap['subjects'])} subjects, 4 folds -> "
          f"{[len(f['test_subjects']) for f in eyediap['folds']]}")
    print(f"eve: train={len(by_split['train'])} val={len(by_split['val'])} test={len(by_split['test'])}, "
          f"oof test sizes {[len(f['test_subjects']) for f in eve['oof_folds']]}")


if __name__ == "__main__":
    main()
