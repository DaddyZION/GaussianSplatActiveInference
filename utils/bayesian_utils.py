"""
Bayesian utility functions for Variational Free Energy (VFE) Gaussian Splatting.

Theoretical Grounding
=====================
This module implements the **Complexity** term of the Variational Free Energy (VFE)
objective from Karl Friston's Free Energy Principle:

    F  =  Complexity  −  Accuracy
       =  KL[ q(θ) ‖ p(θ) ]  −  E_q[ log p(D | θ) ]

where:
    - q(θ) is the approximate posterior over Gaussian parameters (means, scales, opacities),
    - p(θ) is the prior encoding our inductive biases (sparsity, compactness),
    - p(D | θ) is the image-reconstruction likelihood (handled elsewhere).

Minimising F simultaneously maximises reconstruction accuracy while penalising model
complexity, naturally balancing fit against parsimony.

Prior Design Rationale
----------------------
We draw on two complementary lines of work:

1. **VBGS – Variational Bayes Gaussian Splatting** (Ye et al., 2024):
   Uses conjugate priors on Gaussian parameters in a variational Bayes framework,
   enabling closed-form KL computation.  We adopt the *Beta prior on opacity* and
   *LogNormal prior on scale* from this family.

2. **Horseshoe Splatting** (Park et al., 2024):
   Employs structured sparsity priors (horseshoe / half-Cauchy) to aggressively prune
   redundant Gaussians.  Our Beta(0.5, 5.0) default for opacity embodies a similar
   sparsity-inducing philosophy: the prior mass concentrates near α ≈ 0.

Point-Estimate Posterior Simplification
---------------------------------------
Standard 3DGS optimises point estimates (MAP), so the posterior is a delta function:

    q(θ) = δ(θ − θ*)

Under this choice the KL divergence collapses to the **negative log-prior**:

    KL[ δ(θ − θ*) ‖ p(θ) ]  =  −log p(θ*)  +  const

This module therefore computes −log p(θ*) for each parameter group, yielding the
per-Gaussian complexity cost that is summed with the photometric accuracy term to
form the full VFE loss.

Numerical Stability
-------------------
Throughout, we use ``F.softplus`` instead of raw ``log(1 + exp(…))`` or ``log(sigmoid(…))``
to avoid overflow / underflow.  The key identities are:

    log σ(x)       = −softplus(−x)
    log(1 − σ(x))  = −softplus(x)

All operations are fully vectorised — no Python-level loops over Gaussians.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────
#  1.  KL divergence for opacity  (Beta prior)
# ──────────────────────────────────────────────────────────────────────

def compute_kl_opacity(
    raw_opacity: torch.Tensor,
    alpha_prior: float = 0.5,
    beta_prior: float = 5.0,
) -> torch.Tensor:
    """Compute the complexity penalty for Gaussian opacities under a Beta prior.

    In 3D Gaussian Splatting the raw (pre-activation) opacity is stored as an
    unconstrained logit ``o ∈ ℝ``, and the actual opacity is

        α = σ(o)  ∈ (0, 1)

    We place a **Beta(a₀, b₀)** prior on α.  The Beta PDF is

        p(α | a₀, b₀) = α^{a₀−1} · (1−α)^{b₀−1} / B(a₀, b₀)

    The default **(a₀, b₀) = (0.5, 5.0)** concentrates mass near α ≈ 0 (transparent),
    acting as a *sparsity-inducing* prior: Gaussians must "earn" their opacity by
    improving reconstruction accuracy.

    For a point-estimate (delta-function) posterior q(α) = δ(α − σ(o)):

        KL[ q ‖ p ]  ≈  −log p(σ(o))
                      =  −(a₀ − 1)·log σ(o) − (b₀ − 1)·log(1 − σ(o)) + log B(a₀, b₀)

    Using the numerically stable identities:

        log σ(o)      = −softplus(−o)
        log(1 − σ(o)) = −softplus(o)

    we obtain:

        KL_opacity = (a₀ − 1)·softplus(−o) + (b₀ − 1)·softplus(o) + log B(a₀, b₀)

    Parameters
    ----------
    raw_opacity : torch.Tensor
        Pre-sigmoid (logit) opacity values.  Shape ``(N, 1)`` where *N* is the
        number of Gaussians.
    alpha_prior : float
        First shape parameter *a₀* of the Beta prior.  Default ``0.5`` places
        mass near α = 0 (U-shaped component on the left).
    beta_prior : float
        Second shape parameter *b₀* of the Beta prior.  Default ``5.0`` strongly
        penalises high opacity, encouraging sparsity.

    Returns
    -------
    torch.Tensor
        Per-Gaussian KL divergence.  Shape ``(N, 1)``, same as input.
        Retains the computation graph for ``.backward()``.
    """
    # ── log B(a₀, b₀)  =  lgamma(a₀) + lgamma(b₀) − lgamma(a₀ + b₀) ──────────
    # This is a constant w.r.t. the learnable parameters, but we keep it so
    # that the loss magnitude is an interpretable neg-log-probability.
    log_beta_fn: torch.Tensor = (
        torch.lgamma(torch.tensor(alpha_prior, dtype=raw_opacity.dtype, device=raw_opacity.device))
        + torch.lgamma(torch.tensor(beta_prior, dtype=raw_opacity.dtype, device=raw_opacity.device))
        - torch.lgamma(torch.tensor(alpha_prior + beta_prior, dtype=raw_opacity.dtype, device=raw_opacity.device))
    )

    # ── (a₀ − 1) · softplus(−o)  =  −(a₀ − 1) · log σ(o) ─────────────────────
    # Penalises low opacity when a₀ > 1 (encourages opaque).
    # For a₀ < 1 (our default 0.5), the coefficient is *negative*, so this term
    # actually *rewards* low opacity — reinforcing sparsity.
    term_alpha: torch.Tensor = (alpha_prior - 1.0) * F.softplus(-raw_opacity)

    # ── (b₀ − 1) · softplus(o)  =  −(b₀ − 1) · log(1 − σ(o)) ─────────────────
    # Penalises high opacity.  With b₀ = 5 this is the dominant sparsity driver.
    term_beta: torch.Tensor = (beta_prior - 1.0) * F.softplus(raw_opacity)

    # ── KL  =  term_alpha + term_beta + log B(a₀, b₀)  ─────────────────────────
    # Full neg-log-prior under the Beta distribution (up to a constant that
    # cancels in the normalisation but is useful for logging).
    kl: torch.Tensor = term_alpha + term_beta + log_beta_fn

    return kl  # (N, 1)


# ──────────────────────────────────────────────────────────────────────
#  2.  KL divergence for scaling  (LogNormal prior)
# ──────────────────────────────────────────────────────────────────────

def compute_kl_scaling(
    raw_scaling: torch.Tensor,
    mu_prior: float = -3.0,
    sigma_prior: float = 1.0,
) -> torch.Tensor:
    """Compute the complexity penalty for Gaussian scales under a LogNormal prior.

    In 3DGS the raw (pre-activation) scale is ``r ∈ ℝ`` and the actual scale is

        s = exp(r)  > 0

    We place a **LogNormal(μ₀, σ₀)** prior on *s*.  The LogNormal PDF is:

        p(s | μ₀, σ₀) = 1 / (s · σ₀ · √(2π)) · exp( −(log s − μ₀)² / (2σ₀²) )

    Since ``log s = r``, the negative log-prior decomposes as:

        −log p(exp(r))  =  log(σ₀)  +  ½ log(2π)  +  r  +  (r − μ₀)² / (2σ₀²)
                           ╰─────── constant ───────╯   │   ╰── Normal neg-log ──╯
                                                        │
                                                    Jacobian
                                                    d/dr exp(r) = exp(r)

    The **Jacobian term** ``r`` arises because the prior lives on *s* = exp(*r*) but
    optimisation is on *r*.  This is equivalent to placing a Normal prior on *r* and
    adding the log-determinant of the change-of-variables.

    The default **(μ₀, σ₀) = (−3.0, 1.0)** centres the prior on
    ``s = exp(−3) ≈ 0.05``, encouraging compact (small) Gaussians while still
    allowing the model to grow them if the data demands it.

    Parameters
    ----------
    raw_scaling : torch.Tensor
        Pre-exp (log-space) scaling values.  Shape ``(N, 3)`` — one per spatial axis.
    mu_prior : float
        Mean *μ₀* of the Normal distribution on the log-scale.  Default ``−3.0``
        corresponds to a median scale of ~0.05.
    sigma_prior : float
        Standard deviation *σ₀* on the log-scale.  Default ``1.0``.

    Returns
    -------
    torch.Tensor
        Per-Gaussian KL divergence, **summed across the 3 scale axes**.
        Shape ``(N, 1)`` (reduced from ``(N, 3)``).
        Retains the computation graph for ``.backward()``.
    """
    # ── Constant: log(σ₀) + ½ log(2π) ──────────────────────────────────────────
    # Kept for interpretable loss magnitudes; does not affect gradients.
    const: float = math.log(sigma_prior) + 0.5 * math.log(2.0 * math.pi)

    # ── Jacobian term: r  ───────────────────────────────────────────────────────
    # This comes from the change-of-variables s = exp(r).
    # d/ds [log-density] evaluated at s = exp(r) includes log(s) = r.
    jacobian_term: torch.Tensor = raw_scaling  # (N, 3)

    # ── Quadratic (Normal) term: (r − μ₀)² / (2σ₀²) ───────────────────────────
    # Standard neg-log-Normal on the log-scale variable r.
    normal_term: torch.Tensor = (
        (raw_scaling - mu_prior) ** 2 / (2.0 * sigma_prior ** 2)
    )  # (N, 3)

    # ── Per-axis neg-log-prior ──────────────────────────────────────────────────
    #   −log p(s_i) = const + r_i + (r_i − μ₀)² / (2σ₀²)
    kl_per_axis: torch.Tensor = const + jacobian_term + normal_term  # (N, 3)

    # ── Sum over the 3 scale axes  → (N, 1) ────────────────────────────────────
    # Each Gaussian's scale complexity is the sum of its 3 independent axis costs.
    kl: torch.Tensor = kl_per_axis.sum(dim=-1, keepdim=True)  # (N, 1)

    return kl


# ──────────────────────────────────────────────────────────────────────
#  3.  Total KL divergence  (combined complexity penalty)
# ──────────────────────────────────────────────────────────────────────

def compute_total_kl_divergence(
    raw_opacity: torch.Tensor,
    raw_scaling: torch.Tensor,
    opacity_prior_alpha: float = 0.5,
    opacity_prior_beta: float = 5.0,
    scale_prior_mu: float = -3.0,
    scale_prior_sigma: float = 1.0,
    opacity_kl_weight: float = 1.0,
    scale_kl_weight: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Combine opacity and scaling KL terms into a single scalar complexity penalty.

    The total complexity term of the VFE is:

        Complexity  =  E_q[ KL_opacity + KL_scaling ]
                     ≈  (1/N) Σ_i [ w_α · KL_opacity_i  +  w_s · KL_scaling_i ]

    **Mean-reduction is critical**: without averaging over Gaussians, the raw sum
    would scale with *N*, making the trade-off hyperparameter λ dependent on scene
    size.  By averaging we decouple λ from the number of Gaussians, so the same λ
    works across scenes of different densities.

    Parameters
    ----------
    raw_opacity : torch.Tensor
        Pre-sigmoid opacity logits.  Shape ``(N, 1)``.
    raw_scaling : torch.Tensor
        Pre-exp log-scale values.  Shape ``(N, 3)``.
    opacity_prior_alpha, opacity_prior_beta : float
        Beta prior hyperparameters for opacity.
    scale_prior_mu, scale_prior_sigma : float
        LogNormal prior hyperparameters for scale.
    opacity_kl_weight : float
        Relative weight *w_α* for the opacity KL term.  Default ``1.0``.
    scale_kl_weight : float
        Relative weight *w_s* for the scaling KL term.  Default ``1.0``.

    Returns
    -------
    kl_total : torch.Tensor
        Scalar tensor — the mean per-Gaussian weighted complexity.
        Retains the computation graph for ``.backward()``.
    kl_details : dict[str, float]
        Detached diagnostics for logging / TensorBoard:
        ``'kl_opacity_mean'``, ``'kl_scaling_mean'``, ``'kl_total'``.
    """
    # ── Compute per-Gaussian KL for each parameter group ────────────────────────
    kl_opacity: torch.Tensor = compute_kl_opacity(
        raw_opacity, alpha_prior=opacity_prior_alpha, beta_prior=opacity_prior_beta
    )  # (N, 1)

    kl_scaling: torch.Tensor = compute_kl_scaling(
        raw_scaling, mu_prior=scale_prior_mu, sigma_prior=scale_prior_sigma
    )  # (N, 1)

    # ── Weighted combination per Gaussian ───────────────────────────────────────
    #   per_gaussian_kl_i  =  w_α · KL_opacity_i  +  w_s · KL_scaling_i
    per_gaussian_kl: torch.Tensor = (
        opacity_kl_weight * kl_opacity + scale_kl_weight * kl_scaling
    )  # (N, 1)

    # ── Mean over all Gaussians → scalar ────────────────────────────────────────
    # This ensures the complexity term is *intensive* (independent of N),
    # so a single λ_kl works across scenes with varying Gaussian counts.
    kl_total: torch.Tensor = per_gaussian_kl.mean()  # scalar

    # ── Detached diagnostics for logging (no gradient tracking needed) ──────────
    kl_details: Dict[str, float] = {
        "kl_opacity_mean": kl_opacity.mean().item(),
        "kl_scaling_mean": kl_scaling.mean().item(),
        "kl_total": kl_total.item(),
    }

    return kl_total, kl_details


# ──────────────────────────────────────────────────────────────────────
#  4.  λ_KL warmup schedule
# ──────────────────────────────────────────────────────────────────────

def get_lambda_kl(
    iteration: int,
    lambda_kl_max: float,
    warmup_iterations: int,
) -> float:
    """Linear warmup schedule for the KL weight λ.

    During early training the Gaussians are still migrating to useful positions
    and learning coarse geometry.  Applying the full complexity penalty too early
    causes premature pruning — Gaussians are pushed to zero opacity before they
    have had a chance to capture scene content.

    The schedule is:

        λ(t) = λ_max · clamp(t / T_warmup, 0, 1)

    which ramps linearly from 0 to ``λ_max`` over ``T_warmup`` iterations and
    then holds constant.

    This mirrors the "KL annealing" strategy common in VAE training
    (Bowman et al., 2016) and is standard practice in VFE-based 3DGS
    (VBGS, Horseshoe Splatting).

    Parameters
    ----------
    iteration : int
        Current training iteration (0-indexed).
    lambda_kl_max : float
        Maximum (final) KL weight.
    warmup_iterations : int
        Number of iterations over which to linearly ramp λ from 0 to ``λ_max``.

    Returns
    -------
    float
        The KL weight λ(t) for the current iteration.
    """
    # ── Guard: negative iteration → no penalty ──────────────────────────────────
    if iteration < 0:
        return 0.0

    # ── Guard: warmup complete → return maximum ─────────────────────────────────
    if iteration >= warmup_iterations:
        return lambda_kl_max

    # ── Linear ramp: λ(t) = λ_max · (t / T_warmup) ────────────────────────────
    # Continuously differentiable and monotonically increasing.
    return lambda_kl_max * (iteration / warmup_iterations)
