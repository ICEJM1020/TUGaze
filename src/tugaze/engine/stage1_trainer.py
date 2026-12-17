"""Stage 1 single-frame trainer (framework doc §2 engine/stage1_trainer.py).

AMP training with optional warm-up that freezes the covariance branch for the
first epochs (prevents early variance explosion/collapse), best-checkpoint
selection on validation NLL (or MAE for deterministic head), and per-epoch
metrics written to metrics.jsonl.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from tugaze.core.run_utils import get_logger, save_checkpoint
from tugaze.stage1.heads import HeteroscedasticGaussian2DHead, TIP2024LatentParticleHead
from tugaze.stage1.losses import (eds_triplet_loss, energy_loss, nll_loss,
                                  particle_l2_loss, pnmse_loss, prior_kl_loss)


def _batch_inputs(batch, device):
    return (batch["left_eye"].to(device), batch["right_eye"].to(device),
            batch["face"].to(device), batch.get("head_geom").to(device)
            if batch.get("head_geom") is not None else None)


class Stage1Trainer:
    def __init__(self, model, cfg: dict, device: str = "cuda"):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.log = get_logger("stage1", cfg.get("run_dir"))
        tcfg = cfg["train"]
        self.opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"],
                                     weight_decay=tcfg.get("weight_decay", 5e-4))
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=tcfg["epochs"])
        self.scaler = torch.amp.GradScaler("cuda", enabled=tcfg.get("amp", True))

    # ---- per-head loss assembly ----
    def _losses(self, out, y):
        head = self.model.head
        lcfg = self.cfg["loss"]
        metrics = {}
        if isinstance(head, TIP2024LatentParticleHead):
            dist, mu_z, logvar_z = out
            task = lcfg.get("task", "pnmse")
            if task == "pnmse":
                loss_task = pnmse_loss(dist.particles, y, logvar_z,
                                       sigma_a=lcfg.get("sigma_a", 0.1),
                                       num_annotation_samples=lcfg.get("num_annotation_samples", 8))
            elif task == "energy":
                loss_task = energy_loss(dist, y)
            else:
                loss_task = particle_l2_loss(dist, y)
            loss_kl = prior_kl_loss(mu_z, logvar_z)
            loss_eds = eds_triplet_loss(mu_z, logvar_z, y, margin=lcfg.get("triplet_margin", 0.2))
            total = (loss_task + lcfg.get("lambda_kl", 1e-3) * loss_kl
                     + lcfg.get("lambda_align", 0.0) * loss_eds)
            metrics.update(task=float(loss_task), kl=float(loss_kl), eds=float(loss_eds),
                           z_std=float(logvar_z.exp().sqrt().mean()),
                           p_std=float(dist.particles.std(dim=1).mean()))
        else:
            dist = out
            if isinstance(head, HeteroscedasticGaussian2DHead):
                total = nll_loss(dist, y, beta=self.cfg["loss"].get("beta", 0.0))
                metrics.update(nll=float(total), std=float(dist.trace().sqrt().mean()))
            else:  # deterministic
                total = torch.nn.functional.smooth_l1_loss(dist.mu, y)
                metrics.update(smooth_l1=float(total))
        mae = torch.linalg.norm(dist.mu - y, dim=-1).mean()
        metrics.update(total=float(total), mae=float(mae))
        return total, metrics

    def _run_epoch(self, loader, train: bool):
        self.model.train(train)
        sums, n = {}, 0
        torch.set_grad_enabled(train)
        for batch in loader:
            inputs = _batch_inputs(batch, self.device)
            y = batch["pog_cm"].to(self.device)
            with torch.amp.autocast("cuda", enabled=self.cfg["train"].get("amp", True)):
                out = self.model(*inputs)
                loss, metrics = self._losses(out, y)
            if train:
                self.opt.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.scaler.step(self.opt)
                self.scaler.update()
            bs = len(y)
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + v * bs
            n += bs
        return {k: v / n for k, v in sums.items()}

    def _set_cov_frozen(self, frozen: bool):
        head = self.model.head
        if isinstance(head, HeteroscedasticGaussian2DHead):
            for p in head.cov_head.parameters():
                p.requires_grad = not frozen

    def fit(self, train_loader, val_loader):
        cfg, tcfg = self.cfg, self.cfg["train"]
        run_dir = Path(cfg["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = run_dir / "metrics.jsonl"
        warm = tcfg.get("cov_warmup_epochs", 0)
        best = float("inf")
        for epoch in range(1, tcfg["epochs"] + 1):
            self._set_cov_frozen(epoch <= warm)
            t0 = time.time()
            tr = self._run_epoch(train_loader, train=True)
            va = self._run_epoch(val_loader, train=False)
            self.sched.step()
            row = {"epoch": epoch, "secs": round(time.time() - t0, 1),
                   **{f"train_{k}": v for k, v in tr.items()},
                   **{f"val_{k}": v for k, v in va.items()}}
            with open(metrics_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            self.log.info(json.dumps(row))
            crit = va.get("nll", va["mae"]) if self.model.head_name != "det" else va["mae"]
            if crit < best:
                best = crit
                save_checkpoint(run_dir / "ckpt" / "best.pt", model=self.model,
                                optimizer=self.opt, epoch=epoch, config=cfg, metrics=va)
        return best
