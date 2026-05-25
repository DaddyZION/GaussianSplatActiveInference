"""
general_utils — General mathematical utilities for VFE Gaussian Splatting.

Provides pure-PyTorch helper functions for:
  • Sigmoid / logit transforms (activation-space ↔ parameter-space)
  • Quaternion → rotation-matrix conversion
  • Covariance factorisation  Σ = L @ Lᵀ  (scaling × rotation)
  • Symmetric-matrix packing
  • Exponentially-decaying learning-rate schedules
  • Spherical-harmonic ↔ RGB colour-space conversion

All functions operate on batched tensors (no Python loops over Gaussians)
and are numerically stabilised where needed.

Theoretical context
-------------------
In the VFE framework the generative model uses 3D Gaussians whose
parameters (means μ, covariances Σ, opacities α, colours c) are
optimised to minimise

    F  =  -E_q[ln p(y | θ)]  +  KL[q(θ) ‖ p(θ)]

The utilities here support the *parameterisation* of those Gaussians
(e.g. building Σ from scale + rotation, working in logit-space for
opacities) rather than the loss computation itself.
"""

from __future__ import annotations

import math
from typing import Callable

import torch


# ──────────────────────────────────────────────────────────────────────
# Spherical-harmonic constant (zeroth-order, real-valued basis function)
# C0 = 1 / (2 √π)  ≈  0.28209479177387814
# ──────────────────────────────────────────────────────────────────────
C0: float = 0.28209479177387814


# ======================================================================
# 1.  Sigmoid / logit transforms
# ======================================================================

def inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Compute the logit (inverse sigmoid) of *x*.

    .. math::

        \\text{logit}(x) = \\ln\\!\\left(\\frac{x}{1 - x}\\right)

    The input is clamped to [1e-5, 1 − 1e-5] **before** the transform
    to avoid ±∞ outputs at the boundaries of (0, 1).

    Parameters
    ----------
    x : torch.Tensor
        Input tensor with values in (0, 1).

    Returns
    -------
    torch.Tensor
        Logit-transformed tensor, same shape as *x*.
    """
    # Clamp for numerical stability — prevents log(0) or log(−∞)
    x = torch.clamp(x, min=1e-5, max=1.0 - 1e-5)

    # logit(x) = log(x) − log(1 − x)  ≡  log(x / (1 − x))
    return torch.log(x / (1.0 - x))


# ======================================================================
# 2.  Quaternion → rotation matrix
# ======================================================================

def build_rotation(r: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternions to 3 × 3 rotation matrices.

    Uses the standard quaternion-to-rotation formula.  Given a quaternion
    q = (w, x, y, z), the rotation matrix R is:

    .. math::

        R = \\begin{pmatrix}
            1 - 2(y^2+z^2) & 2(xy - wz)     & 2(xz + wy)     \\\\
            2(xy + wz)     & 1 - 2(x^2+z^2) & 2(yz - wx)     \\\\
            2(xz - wy)     & 2(yz + wx)     & 1 - 2(x^2+y^2)
        \\end{pmatrix}

    Parameters
    ----------
    r : torch.Tensor
        Quaternions of shape ``(N, 4)`` with layout ``[w, x, y, z]``.
        They are **normalised** internally so need not be unit quaternions.

    Returns
    -------
    torch.Tensor
        Rotation matrices of shape ``(N, 3, 3)``.
    """
    # --- Normalise to unit quaternions for numerical safety --------
    # ||q|| → 1;  avoids drift during gradient-based optimisation.
    norm = torch.sqrt(
        r[:, 0:1] ** 2 + r[:, 1:2] ** 2 + r[:, 2:3] ** 2 + r[:, 3:4] ** 2
    )
    q = r / (norm + 1e-8)  # (N, 4)

    # --- Unpack quaternion components --------------------------------
    w = q[:, 0]  # scalar part
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    # --- Allocate output (N, 3, 3) on same device / dtype ----------
    N = r.shape[0]
    R = torch.zeros((N, 3, 3), device=r.device, dtype=r.dtype)

    # --- Fill rotation matrix using the quaternion formula ---------
    # Row 0
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    # Row 1
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    # Row 2
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)

    return R


# ======================================================================
# 3.  Covariance factorisation  Σ = L @ Lᵀ
# ======================================================================

def build_scaling_rotation(
    s: torch.Tensor,
    r: torch.Tensor,
) -> torch.Tensor:
    """Build the matrix **L** such that Σ = L @ Lᵀ for each Gaussian.

    The covariance of a 3-D Gaussian is factorised as

    .. math::

        \\Sigma = R \\, S \\, S^{\\!\\top} R^{\\!\\top}
               = (R \\, S)(R \\, S)^{\\!\\top}
               = L \\, L^{\\!\\top}

    where S = diag(s₁, s₂, s₃) is a diagonal scaling matrix and R is
    the rotation matrix obtained from the quaternion *r*.

    This Cholesky-like factorisation guarantees Σ is always symmetric
    positive-definite — a critical requirement for the Gaussian
    generative model in the VFE framework.

    Parameters
    ----------
    s : torch.Tensor
        Scaling vectors of shape ``(N, 3)``.  These are typically stored
        in log-space during optimisation and exponentiated before calling
        this function.
    r : torch.Tensor
        Quaternions of shape ``(N, 4)`` with layout ``[w, x, y, z]``.

    Returns
    -------
    torch.Tensor
        Lower-triangular-ish matrices **L** of shape ``(N, 3, 3)``.
    """
    N = s.shape[0]

    # --- Build diagonal scaling matrix S = diag(s1, s2, s3) --------
    # Shape: (N, 3, 3)
    S = torch.zeros((N, 3, 3), device=s.device, dtype=s.dtype)
    S[:, 0, 0] = s[:, 0]
    S[:, 1, 1] = s[:, 1]
    S[:, 2, 2] = s[:, 2]

    # --- Build rotation matrix R from quaternion --------------------
    R = build_rotation(r)  # (N, 3, 3)

    # --- L = R @ S --------------------------------------------------
    # Σ = L Lᵀ = R S Sᵀ Rᵀ  (rotation applied to anisotropic scales)
    L = torch.bmm(R, S)  # (N, 3, 3)

    return L


# ======================================================================
# 4.  Symmetric-matrix packing
# ======================================================================

def strip_symmetric(sym: torch.Tensor) -> torch.Tensor:
    """Extract upper-triangular elements from batch of symmetric 3×3 matrices.

    For a 3 × 3 symmetric matrix the unique elements are:

    .. math::

        [m_{00},\\; m_{01},\\; m_{02},\\; m_{11},\\; m_{12},\\; m_{22}]

    This packing is useful for efficient storage and transfer of
    covariance matrices to the rasteriser kernel.

    Parameters
    ----------
    sym : torch.Tensor
        Batch of symmetric matrices, shape ``(N, 3, 3)``.

    Returns
    -------
    torch.Tensor
        Upper-triangular elements, shape ``(N, 6)``.
    """
    # Extract the 6 unique elements (row-major upper triangle)
    return torch.stack(
        [
            sym[:, 0, 0],  # m00
            sym[:, 0, 1],  # m01
            sym[:, 0, 2],  # m02
            sym[:, 1, 1],  # m11
            sym[:, 1, 2],  # m12
            sym[:, 2, 2],  # m22
        ],
        dim=-1,
    )  # (N, 6)


# ======================================================================
# 5.  Exponentially-decaying learning-rate schedule
# ======================================================================

def get_expon_lr_func(
    lr_init: float,
    lr_final: float,
    lr_delay_steps: int = 0,
    lr_delay_mult: float = 1.0,
    max_steps: int = 1_000_000,
) -> Callable[[int], float]:
    """Return a callable that computes an exponentially-decaying LR.

    The learning rate at step *t* is:

    .. math::

        \\text{lr}(t) = \\text{delay}(t) \\;\\cdot\\;
            \\text{lr\\_init} \\;\\cdot\\;
            \\left(\\frac{\\text{lr\\_final}}{\\text{lr\\_init}}\\right)^{t / T}

    where *T* = ``max_steps`` and the optional warm-up multiplier is:

    .. math::

        \\text{delay}(t) = \\text{lr\\_delay\\_mult} +
            (1 - \\text{lr\\_delay\\_mult})
            \\sin\\!\\left(\\frac{\\pi}{2}
            \\frac{t}{\\text{lr\\_delay\\_steps}}\\right)

    Parameters
    ----------
    lr_init : float
        Initial learning rate.
    lr_final : float
        Final learning rate (at ``max_steps``).
    lr_delay_steps : int
        Number of warm-up steps (0 = no warm-up).
    lr_delay_mult : float
        Multiplier at step 0 during warm-up.
    max_steps : int
        Total number of training steps.

    Returns
    -------
    Callable[[int], float]
        A function ``lr_func(step) -> learning_rate``.
    """

    def helper(step: int) -> float:
        # --- Warm-up phase (optional) --------------------------------
        if lr_delay_steps > 0 and step < lr_delay_steps:
            # Sinusoidal ramp from lr_delay_mult → 1.0
            delay_rate = lr_delay_mult + (1.0 - lr_delay_mult) * math.sin(
                0.5 * math.pi * step / lr_delay_steps
            )
        else:
            delay_rate = 1.0

        # --- Exponential decay from lr_init → lr_final ---------------
        # progress ∈ [0, 1];  clamped to avoid overshooting past max_steps
        t = min(step / max_steps, 1.0)

        # log-linear interpolation:  lr = lr_init * (lr_final/lr_init)^t
        log_lerp = math.exp(
            math.log(lr_init) * (1.0 - t) + math.log(max(lr_final, 1e-10)) * t
        )

        return delay_rate * log_lerp

    return helper


# ======================================================================
# 6 & 7.  RGB ↔ Spherical Harmonic conversion
# ======================================================================

def RGB2SH(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB colour values to zeroth-order spherical-harmonic coefficients.

    The zeroth-order (DC) real spherical harmonic basis function is

    .. math::

        Y_0^0 = \\frac{1}{2\\sqrt{\\pi}} = C_0

    The SH coefficient that reproduces a given constant colour *c* under
    this basis is:

    .. math::

        \\text{sh} = \\frac{c - 0.5}{C_0}

    The 0.5 offset centres the range so that ``rgb = 0.5`` maps to
    ``sh = 0`` (zero radiance offset).

    Parameters
    ----------
    rgb : torch.Tensor
        Colour tensor with values in [0, 1], arbitrary shape.

    Returns
    -------
    torch.Tensor
        Spherical-harmonic coefficients, same shape as *rgb*.
    """
    # sh = (rgb − 0.5) / C0
    return (rgb - 0.5) / C0


def SH2RGB(sh: torch.Tensor) -> torch.Tensor:
    """Convert zeroth-order spherical-harmonic coefficients back to RGB.

    Inverse of :func:`RGB2SH`:

    .. math::

        \\text{rgb} = C_0 \\cdot \\text{sh} + 0.5

    Parameters
    ----------
    sh : torch.Tensor
        SH coefficients, arbitrary shape.

    Returns
    -------
    torch.Tensor
        RGB values, same shape as *sh*.
    """
    # rgb = C0 * sh + 0.5
    return sh * C0 + 0.5


# ======================================================================
# 8.  Nearest-neighbour distance computation
# ======================================================================

def compute_nearest_neighbor_dist(points: torch.Tensor) -> torch.Tensor:
    """Compute the squared distance to each point's nearest neighbour.

    Used during Gaussian initialisation to set each Gaussian's scale
    proportional to the local point density:  a point in a sparse region
    gets a larger initial scale, while a point in a dense cluster gets a
    smaller one.

    This is a pure-PyTorch fallback for the CUDA ``distCUDA2`` kernel
    used in the original INRIA repository.  It computes the full pairwise
    distance matrix — acceptable for typical SfM point clouds (10k–500k
    points) at initialisation time (called once).

    Parameters
    ----------
    points : torch.Tensor
        Point positions, shape ``(N, 3)``.

    Returns
    -------
    torch.Tensor
        Squared distance to nearest neighbour for each point, shape ``(N,)``.
        Clamped to a minimum of ``1e-7`` to avoid degenerate scales.

    Notes
    -----
    For very large point clouds (>500k) this O(N²) approach may be slow.
    Consider using ``torch_cluster.knn`` or ``simple_knn`` CUDA extensions
    as a drop-in replacement.
    """
    # ── Pairwise squared-distance matrix: ||p_i − p_j||² ────────────
    #   dist[i, j] = Σ_d (p_i^d − p_j^d)²
    #   Using the expansion: ||a−b||² = ||a||² + ||b||² − 2·a·b
    sq_norms = (points ** 2).sum(dim=-1, keepdim=True)          # (N, 1)
    dists = sq_norms + sq_norms.t() - 2.0 * points @ points.t()  # (N, N)

    # ── Set self-distance to +∞ so it's never selected as "nearest" ──
    dists.fill_diagonal_(float("inf"))

    # ── Nearest-neighbour = minimum along each row ───────────────────
    nn_dist2, _ = dists.min(dim=-1)  # (N,)

    # ── Clamp to avoid degenerate (zero) initial scales ──────────────
    nn_dist2 = torch.clamp_min(nn_dist2, 1e-7)

    return nn_dist2
