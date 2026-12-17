"""Logging and checkpoint conventions (Stage 1-4 shared).

Run layout: runs/{exp_id}/{timestamp}/ containing log.txt, config snapshot
(resolved.yaml) and checkpoints under ckpt/{epoch:04d}.pt.
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch


def get_logger(name: str, run_dir: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if run_dir is not None:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(run_dir) / "log.txt")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def save_checkpoint(path, *, model, optimizer=None, epoch: int = 0, config: dict | None = None,
                    metrics: dict | None = None) -> Path:
    """Standard checkpoint: model/optimizer state + epoch + config + metrics."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": model.state_dict(),
        "epoch": epoch,
        "config": config or {},
        "metrics": metrics or {},
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    torch.save(ckpt, path)
    return path


def load_checkpoint(path, model=None, optimizer=None, map_location="cpu") -> dict:
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    if model is not None:
        model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt
