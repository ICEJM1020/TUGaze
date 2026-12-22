"""Stage 1 head/loss smoke tests: shapes, SPD, TIP2024 latent loss wiring (bug-1 regression)."""
import torch

from tugaze.stage1.model import Stage1Model
from tugaze.stage1.losses import eds_triplet_loss, pnmse_loss, prior_kl_loss

B = 4


def _inputs():
    g = torch.Generator().manual_seed(0)
    return (torch.randn(B, 3, 112, 112, generator=g),
            torch.randn(B, 3, 112, 112, generator=g),
            torch.randn(B, 3, 224, 224, generator=g),
            torch.randn(B, 12, generator=g))


def test_det_head_shapes():
    m = Stage1Model(head="det", pretrained=False)
    dist = m(*_inputs())
    assert dist.mu.shape == (B, 2)


def test_gauss_head_spd():
    m = Stage1Model(head="gaussian_2d", pretrained=False)
    dist = m(*_inputs())
    eigs = torch.linalg.eigvalsh(dist.cov())
    assert (eigs > 0).all() and torch.isfinite(dist.log_det()).all()
    tr = dist.trace().sqrt()
    assert (tr >= 0.05).all() and (tr <= 60.0).all()   # bounded std (min/max)


def test_gauss_head_std_bounds_exact():
    """Min std must reach min_std (not softplus(0)+min_std), and L10 must be clamped."""
    head = Stage1Model(head="gaussian_2d", pretrained=False,
                       head_kwargs={"min_std": 0.05, "max_std": 30.0}).head
    h = torch.zeros(3, 256)
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        head.cov_head.bias[:] = torch.tensor([-100.0, 50.0, -100.0])
        L = head(h).cov_tril
        assert torch.allclose(L[0, 0, 0], torch.tensor(0.05), atol=1e-3)   # true min_std floor
        assert torch.allclose(L[0, 1, 1], torch.tensor(0.05), atol=1e-3)
        assert L[0, 1, 0].item() == 30.0                                    # L10 clamped
        head.cov_head.bias[:] = torch.tensor([100.0, -50.0, 100.0])
        L = head(h).cov_tril
        assert L[0, 0, 0].item() <= 30.0 and L[0, 1, 1].item() <= 30.0      # diag clamped
        assert L[0, 1, 0].item() == -30.0


def test_tip24_particles_and_latent():
    m = Stage1Model(head="tip2024_particles", pretrained=False, num_particles=16,
                    head_kwargs={"latent_dim": 64})
    dist, mu_z, logvar_z = m(*_inputs())
    assert dist.particles.shape == (B, 16, 2)
    assert mu_z.shape == (B, 64) and logvar_z.shape == (B, 64)
    y = torch.randn(B, 2)
    for loss in (pnmse_loss(dist.particles, y, logvar_z),
                 prior_kl_loss(mu_z, logvar_z),
                 eds_triplet_loss(mu_z, logvar_z, y, margin=0.2)):
        assert loss.ndim == 0 and torch.isfinite(loss)


def test_kde_nll_finite_on_outliers():
    """KDE-NLL must stay finite in fp32 even for far-outlier labels (logsumexp)."""
    from tugaze.math.scoring_rules import kde_nll
    particles = torch.randn(4, 16, 2) * 0.1
    y = torch.full((4, 2), 1e6)                       # extreme outlier
    nll = kde_nll(particles, y)
    assert torch.isfinite(nll).all()


def test_fp16_moments_upcast():
    """moments_from_particles must accept fp16 (AMP) without cholesky failure."""
    from tugaze.core.distributions import moments_from_particles
    mu, L = moments_from_particles(torch.randn(4, 16, 2, dtype=torch.float16))
    assert mu.dtype == torch.float32 and L.dtype == torch.float32
    assert (torch.linalg.eigvalsh(L @ L.mT) > 0).all()


def test_backbone_variants():
    """Phase 1.3 backbone ablation: convnext_tiny / vit_b_16 forward shapes."""
    for arch in ("convnext_tiny", "vit_b_16"):
        m = Stage1Model(head="det", pretrained=False, backbone=arch)
        dist = m(*_inputs())
        assert dist.mu.shape == (B, 2), arch


def test_ranking_loss_ordering():
    """Variance ordering must follow error ordering; zero loss when it does."""
    from tugaze.core.distributions import GazeDistribution
    from tugaze.stage1.losses import ranking_loss
    y = torch.zeros(2, 2)
    mu = torch.tensor([[0.0, 0.0], [2.0, 0.0]])               # errors 0 and 2
    good = GazeDistribution(mu=mu, cov_tril=torch.stack([torch.eye(2) * 0.1, torch.eye(2) * 3.0]))
    bad = GazeDistribution(mu=mu, cov_tril=torch.stack([torch.eye(2) * 3.0, torch.eye(2) * 0.1]))
    assert ranking_loss(good, y, err_margin=0.5).item() == 0.0
    assert ranking_loss(bad, y, err_margin=0.5).item() > 0.0


def test_pnmse_uses_full_latent_dims():
    """Bug-1 regression: every latent dim must influence sigma_g.

    Perturbing ANY logvar dim (not just the first two) must change the loss.
    """
    g = torch.Generator().manual_seed(1)
    particles = torch.randn(8, 4, 2, generator=g)
    y = torch.randn(8, 2, generator=g)
    logvar = torch.zeros(8, 64)
    base = pnmse_loss(particles, y, logvar)
    for dim in (0, 1, 2, 33, 63):
        lv = logvar.clone(); lv[:, dim] = 1.0
        assert not torch.isclose(pnmse_loss(particles, y, lv), base), f"dim {dim} ignored"
