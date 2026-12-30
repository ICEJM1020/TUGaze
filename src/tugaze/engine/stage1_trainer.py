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
from tugaze.stage1.heads import (DeterministicHead, HeteroscedasticGaussian2DHead,
                                 TIP2024LatentParticleHead)
from tugaze.stage1.losses import (eds_triplet_loss, energy_loss, nll_loss,
                                  particle_l2_loss, pnmse_loss, prior_kl_loss,
                                  ranking_loss)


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
            nll = nll_loss(dist, y)          # for ckpt selection / monitoring
            metrics.update(task=float(loss_task), kl=float(loss_kl), eds=float(loss_eds),
                           nll=float(nll),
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
        lam_rank = self.cfg["loss"].get("ranking_lambda", 0.0)
        if lam_rank > 0 and not isinstance(head, DeterministicHead):
            rank = ranking_loss(dist, y, err_margin=self.cfg["loss"].get("rank_err_margin", 0.1))
            total = total + lam_rank * rank
            metrics["rank"] = float(rank)
        mae = torch.linalg.norm(dist.mu - y, dim=-1).mean()
        metrics.update(total=float(total), mae=float(mae))
        return total, metrics

    def _run_epoch(self, loader, train: bool, step_log=None):
        self.model.train(train)
        sums, n = {}, 0
        eval_d2, eval_ldet, eval_err, eval_var = [], [], [], []
        with torch.set_grad_enabled(train):
            for i, batch in enumerate(loader):
                inputs = _batch_inputs(batch, self.device)
                y = batch["pog_cm"].to(self.device)
                with torch.amp.autocast("cuda", enabled=self.cfg["train"].get("amp", True)):
                    out = self.model(*inputs)
                loss, metrics = self._losses(out, y)   # losses upcast internally (fp16-safe)
                if train:
                    self.opt.zero_grad(set_to_none=True)
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                    self.scaler.step(self.opt)
                    self.scaler.update()
                elif not isinstance(self.model.head, DeterministicHead):
                    dist = out[0] if isinstance(out, tuple) else out
                    with torch.no_grad():
                        z = torch.linalg.solve_triangular(
                            dist.cov_tril.float(), (y - dist.mu.float()).unsqueeze(-1),
                            upper=False).squeeze(-1)
                        eval_d2.append(z.pow(2).sum(-1).cpu())
                        eval_ldet.append(dist.log_det().float().cpu())
                        eval_err.append(torch.linalg.norm(dist.mu.float() - y, dim=-1).cpu())
                        eval_var.append(dist.trace().float().cpu())
                bs = len(y)
                for k, v in metrics.items():
                    sums[k] = sums.get(k, 0.0) + v * bs
                n += bs
                if step_log is not None and i % 50 == 0:
                    step_log(metrics)
        out_metrics = {k: v / n for k, v in sums.items()}
        if eval_d2:
            import math
            import numpy as np
            from scipy.stats import spearmanr
            d2 = torch.cat(eval_d2).double().numpy()
            ldet = torch.cat(eval_ldet).double().numpy()
            err = torch.cat(eval_err).numpy()
            var = torch.cat(eval_var).numpy()
            # closed-form temperature calibration on the val set (tau^2 = E[d^2]/2)
            tau2 = max(d2.mean() / 2.0, 1e-8)
            nll_cal = 0.5 * (2 * math.log(2 * math.pi) + ldet + 2 * math.log(tau2)
                             + d2 / tau2).mean()
            out_metrics["nll_cal"] = float(nll_cal)
            out_metrics["spearman"] = float(spearmanr(err, var).statistic)
        return out_metrics

    def _set_cov_frozen(self, frozen: bool):
        head = self.model.head
        if isinstance(head, HeteroscedasticGaussian2DHead):
            for p in head.cov_head.parameters():
                p.requires_grad = not frozen

    def fit(self, train_loader, val_loader):
        from torch.utils.tensorboard import SummaryWriter
        cfg, tcfg = self.cfg, self.cfg["train"]
        run_dir = Path(cfg["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = run_dir / "metrics.jsonl"
        writer = SummaryWriter(run_dir / "tb")
        warm = tcfg.get("cov_warmup_epochs", 0)
        best = float("inf")
        step = 0
        for epoch in range(1, tcfg["epochs"] + 1):
            self._set_cov_frozen(epoch <= warm)
            t0 = time.time()

            def step_log(m, _epoch=epoch):
                nonlocal step
                step += 50
                writer.add_scalar("batch/total", m["total"], step)
                writer.add_scalar("batch/mae", m["mae"], step)

            tr = self._run_epoch(train_loader, train=True, step_log=step_log)
            va = self._run_epoch(val_loader, train=False)
            self.sched.step()
            for k, v in tr.items():
                writer.add_scalar(f"train/{k}", v, epoch)
            for k, v in va.items():
                writer.add_scalar(f"val/{k}", v, epoch)
            writer.add_scalar("lr", self.opt.param_groups[0]["lr"], epoch)
            row = {"epoch": epoch, "secs": round(time.time() - t0, 1),
                   **{f"train_{k}": v for k, v in tr.items()},
                   **{f"val_{k}": v for k, v in va.items()}}
            with open(metrics_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            self.log.info(json.dumps(row))
            # select on calibration-adjusted val NLL (removes the global dispersion
            # dof, so overconfident early epochs stop winning best.pt)
            crit = va.get("nll_cal", va.get("nll", va["mae"])) \
                if self.model.head_name != "det" else va["mae"]
            if crit < best and epoch > warm:     # never save best.pt during cov warm-up
                best = crit
                writer.add_scalar("best/val_crit", crit, epoch)
                save_checkpoint(run_dir / "ckpt" / "best.pt", model=self.model,
                                optimizer=self.opt, epoch=epoch, config=cfg, metrics=va)
        if best == float("inf"):                 # epochs <= warm: save final epoch as fallback
            save_checkpoint(run_dir / "ckpt" / "best.pt", model=self.model,
                            optimizer=self.opt, epoch=tcfg["epochs"], config=cfg, metrics=va)
        writer.close()
        return best
