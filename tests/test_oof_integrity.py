"""OOF leak-integrity tests (framework doc §7): no subject's OOF cache may be
produced by a model that saw that subject in training; split pools are disjoint.

The split-definition part runs always; the cache-scan part skips when no cache
has been exported yet.
"""
import glob
import json
from pathlib import Path

import h5py
import pytest

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "splits"


def _load(name):
    return json.loads((SPLITS / f"{name}_splits.json").read_text())


def test_eyediap_folds_partition():
    sp = _load("eyediap")
    all_subj = set(sp["subjects"])
    seen = []
    for f in sp["folds"]:
        tr, te = set(f["train_subjects"]), set(f["test_subjects"])
        assert not (tr & te), f"fold {f['fold_id']}: train/test overlap"
        assert tr | te == all_subj, f"fold {f['fold_id']}: not a full partition"
        seen += f["test_subjects"]
    assert sorted(seen) == sorted(all_subj), "test subjects must cover all 14 exactly once"


def test_eve_splits_disjoint():
    sp = _load("eve")
    tr, va, te = (set(sp["splits"][k]) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    for f in sp["oof_folds"]:
        assert set(f["train_subjects"]) | set(f["test_subjects"]) == tr
        assert not (set(f["train_subjects"]) & set(f["test_subjects"]))


def _oof_ckpt_map():
    """subject -> (oof_fold_id, ckpt_hash) from exported caches."""
    out = {}
    for f in glob.glob(str(ROOT / "cache" / "*" / "*" / "clean" / "oof" / "subj_*" / "*.h5")):
        with h5py.File(f, "r") as h:
            subj = str(h.attrs["subject_id"])
            out.setdefault(subj, set()).add(
                (int(h.attrs["oof_fold_id"]), str(h.attrs["stage1_ckpt_hash"])))
    return out


def test_oof_cache_metadata_no_leak():
    caches = _oof_ckpt_map()
    if not caches:
        pytest.skip("no exported OOF cache found")
    sp_eyediap = _load("eyediap")
    folds = {f["fold_id"]: f for f in sp_eyediap["folds"]}
    for subj, metas in caches.items():
        for fold_id, _ in metas:
            if fold_id < 0:
                continue
            if subj in folds.get(fold_id, {}).get("test_subjects", []):
                assert subj not in folds[fold_id]["train_subjects"]
            # a subject's OOF cache must come from the fold where it is held out
            if subj in sp_eyediap["subjects"]:
                expected = [f["fold_id"] for f in sp_eyediap["folds"]
                            if subj in f["test_subjects"]]
                assert fold_id in expected, \
                    f"{subj}: cached from fold {fold_id}, expected {expected}"
