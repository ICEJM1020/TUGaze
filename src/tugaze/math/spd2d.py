"""2x2 SPD matrix operators with closed-form numerics (framework doc §4.1).

All covariance algebra in TUGaze goes through this module; business code must
never call ``torch.inverse`` on covariance/precision matrices directly.
"""
import math

import torch
import torch.nn.functional as F

_LOG_2PI = math.log(2.0 * math.pi)


def raw_to_cholesky(raw_3d: torch.Tensor, min_std: float = 1e-2) -> torch.Tensor:
    """Map raw network output [a, b, c] to lower-triangular L with softplus diagonals.

    L_00 = softplus(a) + min_std, L_10 = b, L_11 = softplus(c) + min_std,
    guaranteeing Sigma = L L^T is strictly positive definite.
    """
    a, b, c = raw_3d.unbind(-1)
    zero = torch.zeros_like(a)
    rows = [
        torch.stack([F.softplus(a) + min_std, zero], dim=-1),
        torch.stack([b, F.softplus(c) + min_std], dim=-1),
    ]
    return torch.stack(rows, dim=-2)


def cov_from_cholesky(L: torch.Tensor) -> torch.Tensor:
    """Sigma = L @ L^T."""
    return L @ L.mT


def log_det_from_cholesky(L: torch.Tensor) -> torch.Tensor:
    """Closed-form log det Sigma = 2 (log L_00 + log L_11)."""
    return 2.0 * (torch.log(L[..., 0, 0]) + torch.log(L[..., 1, 1]))


def precision_from_cholesky(L: torch.Tensor) -> torch.Tensor:
    """Precision Lambda = Sigma^{-1} via triangular solve (no explicit inverse)."""
    eye = torch.eye(2, dtype=L.dtype, device=L.device).expand(L.shape)
    X = torch.linalg.solve_triangular(L, eye, upper=False)  # X = L^{-1}
    return X.mT @ X


def mahalanobis_sq(diff: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Squared Mahalanobis distance diff^T Sigma^{-1} diff via triangular solve."""
    z = torch.linalg.solve_triangular(L, diff.unsqueeze(-1), upper=False)
    return z.squeeze(-1).pow(2).sum(-1)


def _eigh2(mat: torch.Tensor):
    """Closed-form eigendecomposition of symmetric 2x2 matrices.

    Returns (l1, l2, v1, v2) with l1 >= l2 and orthonormal eigenvector pairs.
    """
    a, b, c = mat[..., 0, 0], mat[..., 0, 1], mat[..., 1, 1]
    tau = 0.5 * (a + c)
    delta = torch.sqrt((0.5 * (a - c)).pow(2) + b.pow(2))
    l1, l2 = tau + delta, tau - delta
    tiny = b.abs() < 1e-12
    # eigenvector of l1: (b, l1 - a) when off-diagonal non-zero; axis-aligned otherwise
    vx = torch.where(tiny, torch.ones_like(b), b)
    vy = torch.where(tiny, torch.zeros_like(b), l1 - a)
    swap = tiny & (a < c)  # l1 == c, eigenvector is e2
    vx = torch.where(swap, torch.zeros_like(b), vx)
    vy = torch.where(swap, torch.ones_like(b), vy)
    n = torch.sqrt(vx.pow(2) + vy.pow(2)).clamp_min(1e-20)
    v1 = torch.stack([vx / n, vy / n], dim=-1)
    v2 = torch.stack([-v1[..., 1], v1[..., 0]], dim=-1)
    return l1, l2, v1, v2


def _sym(mat: torch.Tensor) -> torch.Tensor:
    return 0.5 * (mat + mat.mT)


def spd_clamp(mat_2x2: torch.Tensor, min_eig: float = 1e-4, max_eig: float = 1e4) -> torch.Tensor:
    """Clamp eigenvalues of symmetric 2x2 matrices into [min_eig, max_eig].

    Used after subtracting Lambda_0 / Sigma_b to restore positive definiteness.
    """
    mat = _sym(mat_2x2)
    l1, l2, v1, v2 = _eigh2(mat)
    l1 = l1.clamp(min_eig, max_eig)
    l2 = l2.clamp(min_eig, max_eig)
    out = l1.unsqueeze(-1).unsqueeze(-1) * _outer(v1) + l2.unsqueeze(-1).unsqueeze(-1) * _outer(v2)
    return _sym(out)


def precision_floor_clamp(prec_post: torch.Tensor, prec_prior: torch.Tensor) -> torch.Tensor:
    """Enforce Loewner order Lambda_post >= Lambda_prior.

    Projects D = Lambda_post - Lambda_prior onto the PSD cone (negative
    eigenvalues clipped to 0) and returns Lambda_prior + PSD(D).
    """
    d = _sym(prec_post - prec_prior)
    l1, l2, v1, v2 = _eigh2(d)
    out = prec_prior + l1.clamp_min(0).unsqueeze(-1).unsqueeze(-1) * _outer(v1) \
        + l2.clamp_min(0).unsqueeze(-1).unsqueeze(-1) * _outer(v2)
    return _sym(out)


def _outer(v: torch.Tensor) -> torch.Tensor:
    return v.unsqueeze(-1) * v.unsqueeze(-2)


def gaussian_log_det_const() -> float:
    """d * log(2*pi) for d=2, shared by NLL implementations."""
    return 2.0 * _LOG_2PI
