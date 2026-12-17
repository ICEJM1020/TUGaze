"""2x2 SPD numerical boundary tests (framework doc §7)."""
import torch

from tugaze.math import spd2d


def _rand_sym(batch, seed):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(batch, generator=g) ** 2 + 1e-3
    b = torch.randn(batch, generator=g) * 3
    c = torch.randn(batch, generator=g) ** 2 + 1e-3
    m = torch.zeros(batch, 2, 2)
    m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1] = a, b, b, c
    return m


def _min_eig(mat):
    return torch.linalg.eigvalsh(mat)[..., 0]


def test_raw_to_cholesky_spd():
    g = torch.Generator().manual_seed(0)
    raw = torch.randn(1000, 3, generator=g) * 5  # extreme raw values incl. large negatives
    L = spd2d.raw_to_cholesky(raw)
    assert (L[..., 0, 0] >= 1e-2).all() and (L[..., 1, 1] >= 1e-2).all()
    assert (L[..., 0, 1] == 0).all()
    cov = spd2d.cov_from_cholesky(L)
    assert (_min_eig(cov) > 0).all()


def test_spd_clamp_near_singular_and_subtracted():
    # near-singular, highly anisotropic, and indefinite (post Lambda_0 / Sigma_b subtraction)
    mats = torch.tensor([
        [[1e-8, 0.0], [0.0, 1e-8]],          # near-singular isotropic
        [[1e4, 9999.99], [9999.99, 1e4]],    # huge, near-degenerate anisotropic
        [[-3.0, 0.5], [0.5, -2.0]],          # indefinite after subtraction
        [[0.0, 0.0], [0.0, 0.0]],            # fully cancelled
        [[5.0, 0.0], [0.0, 1e-6]],           # axis-aligned degenerate
    ])
    out = spd2d.spd_clamp(mats, min_eig=1e-4, max_eig=1e4)
    eigs = torch.linalg.eigvalsh(out)
    assert (eigs >= 1e-4 - 1e-9).all() and (eigs <= 1e4 + 1e-6).all()
    assert torch.isfinite(out).all()
    assert torch.allclose(out, out.mT, atol=1e-10)


def test_spd_clamp_preserves_in_range():
    m = _rand_sym(64, 1) @ _rand_sym(64, 1).mT  # SPD
    out = spd2d.spd_clamp(m)
    assert torch.allclose(out, m, atol=1e-4)


def test_precision_matches_inverse():
    g = torch.Generator().manual_seed(2)
    L = spd2d.raw_to_cholesky(torch.randn(128, 3, generator=g, dtype=torch.float64))
    prec = spd2d.precision_from_cholesky(L)
    assert torch.allclose(prec, torch.linalg.inv(spd2d.cov_from_cholesky(L)), atol=1e-8)


def test_log_det_and_mahalanobis():
    g = torch.Generator().manual_seed(3)
    L = spd2d.raw_to_cholesky(torch.randn(64, 3, generator=g))
    cov = spd2d.cov_from_cholesky(L)
    assert torch.allclose(spd2d.log_det_from_cholesky(L), torch.logdet(cov), atol=1e-4)
    diff = torch.randn(64, 2, generator=g)
    maha = spd2d.mahalanobis_sq(diff, L)
    ref = torch.einsum("...i,...ij,...j->...", diff, torch.linalg.inv(cov), diff)
    assert torch.allclose(maha, ref, atol=1e-3)
    assert (maha >= 0).all()


def test_precision_floor_clamp_loewner():
    g = torch.Generator().manual_seed(4)
    Lp = spd2d.raw_to_cholesky(torch.randn(64, 3, generator=g, dtype=torch.float64))
    prior_prec = spd2d.precision_from_cholesky(Lp)
    # simulate degenerate discriminative subtraction making post < prior
    post_prec = prior_prec - _rand_sym(64, 5).abs().to(torch.float64) * 0.5
    fixed = spd2d.precision_floor_clamp(post_prec, prior_prec)
    diff = fixed - prior_prec
    assert (_min_eig(diff) >= -1e-10).all()         # Loewner: fixed >= prior
    assert torch.isfinite(fixed).all()
