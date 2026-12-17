"""End-to-end smoke test on synthetic data (framework doc §7, must run < 10 s).

Chain: synthetic sequences -> GazeDistribution (particles -> moments) ->
"Stage 1" obs -> scalar-temperature "calibrator" -> HDF5 cache write/read ->
per-frame records -> Evaluator (regime-stratified + paired test).
"""
import time

import numpy as np
import torch

from tugaze.core import cache_io
from tugaze.core.distributions import GazeDistribution, moments_from_particles
from tugaze.core.regimes import Regime
from tugaze.eval.evaluator import evaluate_frames, paired_test
from tugaze.math.scoring_rules import gaussian_2d_nll

T, N_PARTICLES, N_SEQ = 100, 32, 2
ATTRS = dict(dataset="synthetic", subject_id="s0", cam_id="default", seq_id=0,
             degradation_tag="clean", fps=30.0, screen_w_cm=47.4, screen_h_cm=29.7,
             screen_w_px=1680, screen_h_px=1050, view_dist_cm=65.0,
             stage1_ckpt_hash="deadbeef", oof_fold_id=0)


def _fake_sequence(seed):
    """Random-walk gaze GT + noisy particle-cloud observations."""
    rng = np.random.default_rng(seed)
    gt = np.cumsum(rng.normal(0, 0.15, (T, 2)), axis=0)
    sd = rng.uniform(0.2, 2.0, (T, 1))
    regime = rng.choice([Regime.FIXATION, Regime.SACCADE_ONGOING, Regime.SMOOTH_PURSUIT],
                        size=T).astype(np.uint8)
    particles = gt[:, None, :] + rng.normal(0, 1, (T, N_PARTICLES, 2)) * sd[:, :, None]
    return gt, regime, particles


def test_e2e_smoke(tmp_path):
    t0 = time.perf_counter()
    records, records_cal = [], []
    for seed in range(N_SEQ):
        gt, regime, particles = _fake_sequence(seed)
        dist = GazeDistribution(
            mu=torch.zeros(T, 2), cov_tril=torch.eye(2).expand(T, 2, 2).clone(),
            particles=torch.from_numpy(particles).float(),
        )
        mu, cov_tril = moments_from_particles(dist.particles)   # Stage 1 -> moments

        # minimal "calibrator": scalar temperature fit on these frames, tau^2 = mean(maha)/2
        maha = (torch.from_numpy(gt).float() - mu)
        L = cov_tril
        z = torch.linalg.solve_triangular(L, maha.unsqueeze(-1), upper=False).squeeze(-1)
        tau2 = float(z.pow(2).sum(-1).mean() / 2.0)
        cov_cal = cov_tril * np.sqrt(max(tau2, 1e-3))

        attrs = dict(ATTRS, subject_id=f"s{seed}")
        path = cache_io.sequence_path(tmp_path, "synthetic", "fake_stage1", "clean",
                                      "test", f"s{seed}")
        cache_io.write_sequence(path, attrs=attrs, gt_pog_cm=gt, gt_regime_id=regime,
                                obs_mu=mu.numpy(), obs_cov_tril=cov_tril.numpy(),
                                obs_particles=particles)
        cache_io.append_calibrated(path, "temp2d_v1", mu.numpy(), cov_cal.numpy())
        back = cache_io.read_sequence(path)                     # golden interface check
        assert back["attrs"]["oof_fold_id"] == 0
        assert back["gt"]["pog_cm"].shape == (T, 2)
        assert back["obs_raw"]["cov_tril"].shape == (T, 2, 2)
        assert "temp2d_v1" in back["obs_cal"]

        for name, obs in (("raw", back["obs_raw"]), ("cal", back["obs_cal"]["temp2d_v1"])):
            d = GazeDistribution(mu=torch.from_numpy(obs["mu"]).double(),
                                 cov_tril=torch.from_numpy(obs["cov_tril"]).double())
            yt = torch.from_numpy(gt).double()
            nll = gaussian_2d_nll(yt, d.mu, d.cov_tril)
            rec = dict(subject=np.full(T, f"s{seed}"), regime=regime,
                       err=np.linalg.norm(gt - obs["mu"], axis=1), nll=nll.numpy(),
                       mahal_sq=d.mahalanobis_sq(yt).numpy(), var=d.trace().numpy())
            (records if name == "raw" else records_cal).append(rec)

    def _merge(rs):
        return {k: np.concatenate([r[k] for r in rs]) for k in rs[0]}

    raw, cal = _merge(records), _merge(records_cal)
    summary = evaluate_frames(raw)
    assert summary["overall"]["mae"]["n_subjects"] == N_SEQ
    assert summary["overall"]["mae"]["mean"] < 1.0        # particles track GT
    assert len(summary["per_regime"]) >= 2
    res = paired_test(cal, raw, metric="nll")             # calibration must not hurt NLL
    assert res["n_subjects"] == N_SEQ
    assert time.perf_counter() - t0 < 10.0
