"""
Photometric Loss Utilities — ACCURACY Term of Variational Free Energy (VFE).

Theoretical Grounding
=====================
In the Free Energy Principle, the Variational Free Energy (VFE) decomposes as:

    F  =  Accuracy  +  λ · Complexity

where:
    • **Accuracy** = −E_q[log p(D | θ)]
        Measures how well the rendered (predicted) image matches the ground-truth
        observation.  A lower reconstruction error → higher accuracy → lower F.
    • **Complexity** = KL[ q(θ) ‖ p(θ) ]
        Penalises deviation of the variational posterior from the prior (handled
        elsewhere, e.g. in the adaptive density controller).

This module implements the *Accuracy* term.  Following the standard 3DGS / INRIA
formulation, the photometric accuracy loss is a convex combination of L1 and
DSSIM (structural dissimilarity):

    Accuracy  ≈  (1 − λ_dssim) · L1(I_pred, I_gt)
                + λ_dssim     · (1 − SSIM(I_pred, I_gt))

Minimising this loss is equivalent to maximising the expected log-likelihood
of the observed image under the current Gaussian splat parameters θ.

References
----------
[1] Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field
    Rendering", SIGGRAPH 2023.
[2] Friston, "The free-energy principle: a unified brain theory?",
    Nature Reviews Neuroscience, 2010.
[3] Wang et al., "Image Quality Assessment: From Error Visibility to
    Structural Similarity", IEEE TIP, 2004.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
from typing import Optional


# ---------------------------------------------------------------------------
# 1.  Element-wise reconstruction losses
# ---------------------------------------------------------------------------

def l1_loss(network_output: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Compute the mean absolute error (L1) between predicted and ground-truth.

    In VFE terms this is a component of the **Accuracy** term:
        L1 = (1/N) Σ |I_pred − I_gt|

    Assuming a Laplacian observation model  p(D|θ) ∝ exp(−|I_pred − I_gt| / b),
    the negative log-likelihood reduces (up to constants) to the L1 norm.

    Parameters
    ----------
    network_output : torch.Tensor
        Rendered image from the Gaussian splatting rasteriser, shape (C, H, W).
    gt : torch.Tensor
        Ground-truth observed image, same shape as *network_output*.

    Returns
    -------
    torch.Tensor
        Scalar mean absolute error.
    """
    # ── Accuracy / L1:  −log p(D|θ)  under Laplacian likelihood ──
    return torch.abs(network_output - gt).mean()


def l2_loss(network_output: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Compute the mean squared error (L2) between predicted and ground-truth.

    Under a Gaussian observation model  p(D|θ) ∝ exp(−‖I_pred − I_gt‖² / 2σ²),
    the negative log-likelihood (Accuracy term) reduces to the L2 norm.

    Parameters
    ----------
    network_output : torch.Tensor
        Rendered image, shape (C, H, W).
    gt : torch.Tensor
        Ground-truth image, same shape.

    Returns
    -------
    torch.Tensor
        Scalar mean squared error.
    """
    # ── Accuracy / L2:  −log p(D|θ)  under Gaussian likelihood ──
    return ((network_output - gt) ** 2).mean()


# ---------------------------------------------------------------------------
# 2.  SSIM helpers — Gaussian windowing
# ---------------------------------------------------------------------------

def gaussian(window_size: int, sigma: float) -> torch.Tensor:
    """Create a normalised 1-D Gaussian kernel for SSIM local statistics.

    The kernel is used as the weighting function w(x) in the SSIM formula,
    replacing a simple box filter with a perceptually motivated Gaussian
    envelope that down-weights pixels far from the centre of the window.

    Parameters
    ----------
    window_size : int
        Spatial extent of the kernel (number of taps).
    sigma : float
        Standard deviation of the Gaussian distribution.

    Returns
    -------
    torch.Tensor
        1-D tensor of shape ``(window_size,)`` summing to 1.
    """
    # ── Build unnormalised Gaussian weights: g(x) = exp(−(x−μ)² / 2σ²) ──
    coords = torch.arange(window_size, dtype=torch.float32)
    mu = (window_size - 1) / 2.0  # centre of the kernel
    gauss = torch.exp(-((coords - mu) ** 2) / (2.0 * sigma ** 2))

    # ── Normalise so weights sum to 1  (discrete probability distribution) ──
    return gauss / gauss.sum()


def create_window(window_size: int, channel: int) -> torch.Tensor:
    """Build a 2-D separable Gaussian window for multi-channel SSIM.

    The 2-D window is the outer product of two identical 1-D Gaussians:
        W(x, y) = g(x) · g(y)ᵀ

    The same window is replicated across all colour channels so that a
    single ``F.conv2d`` call with ``groups=channel`` computes per-channel
    local statistics simultaneously.

    Parameters
    ----------
    window_size : int
        Spatial size of the square window (height = width).
    channel : int
        Number of image channels (e.g. 3 for RGB).

    Returns
    -------
    torch.Tensor
        Shape ``(channel, 1, window_size, window_size)`` — ready for use
        as a depth-wise convolution kernel.
    """
    # ── 1-D Gaussian kernel ──
    _1d_kernel = gaussian(window_size, sigma=1.5).unsqueeze(1)  # (W, 1)

    # ── Outer product → 2-D kernel: W = g · gᵀ ──
    _2d_kernel = _1d_kernel.mm(_1d_kernel.t())  # (W, W)

    # ── Expand to (channel, 1, W, W) for depth-wise conv ──
    window = _2d_kernel.float().unsqueeze(0).unsqueeze(0)       # (1, 1, W, W)
    window = window.expand(channel, 1, window_size, window_size).contiguous()

    return window


# ---------------------------------------------------------------------------
# 3.  SSIM — Structural Similarity Index (Accuracy sub-component)
# ---------------------------------------------------------------------------

def _ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window: torch.Tensor,
    window_size: int,
    channel: int,
    size_average: bool = True,
) -> torch.Tensor:
    """Internal SSIM computation with a pre-built Gaussian window.

    Implements the full SSIM formula from Wang et al. (2004):

        SSIM(x, y) = [ (2 μ_x μ_y + C1)(2 σ_xy + C2) ]
                      / [ (μ_x² + μ_y² + C1)(σ_x² + σ_y² + C2) ]

    All local statistics (μ, σ², σ_xy) are computed via Gaussian-weighted
    depth-wise convolutions — fully vectorised, no Python loops.

    In VFE terms, DSSIM = (1 − SSIM) / 2 provides a *perceptual* accuracy
    signal that penalises structural distortions invisible to pixel-wise
    metrics (L1/L2).

    Parameters
    ----------
    img1, img2 : torch.Tensor
        Images to compare, shape ``(B, C, H, W)`` with values in [0, 1].
    window : torch.Tensor
        Pre-computed Gaussian window, shape ``(C, 1, W, W)``.
    window_size : int
        Spatial size of the window.
    channel : int
        Number of colour channels.
    size_average : bool
        If True, return a scalar mean; otherwise return the per-pixel SSIM map.

    Returns
    -------
    torch.Tensor
        Scalar SSIM value (if *size_average*) or per-pixel map.
    """
    pad = window_size // 2

    # ── Local means: μ_x = Σ w·x ,  μ_y = Σ w·y ──
    # Depth-wise conv (groups=channel) applies the Gaussian window independently
    # per channel — equivalent to computing weighted local averages.
    mu1 = F.conv2d(img1, window, padding=pad, groups=channel)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channel)

    # ── Squared means: μ_x², μ_y², μ_x·μ_y ──
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    # ── Local variances & covariance (unbiased-ish, using E[X²]−E[X]²) ──
    # σ_x²  = E[x²] − μ_x²
    # σ_y²  = E[y²] − μ_y²
    # σ_xy  = E[x·y] − μ_x·μ_y
    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channel) - mu1_mu2

    # ── Stability constants (prevent division by zero) ──
    # C1 = (K1 · L)² ,  C2 = (K2 · L)²   with L=1 (dynamic range), K1=0.01, K2=0.03
    C1: float = 0.01 ** 2   # = 1e-4
    C2: float = 0.03 ** 2   # = 9e-4

    # ── SSIM formula ──
    # Numerator:   (2μ₁μ₂ + C1) · (2σ₁₂ + C2)
    # Denominator: (μ₁² + μ₂² + C1) · (σ₁² + σ₂² + C2)
    ssim_map = ((2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window_size: int = 11,
    size_average: bool = True,
) -> torch.Tensor:
    """Compute the Structural Similarity Index (SSIM) between two images.

    SSIM is the *perceptual* component of the Accuracy term in VFE.  The
    combined photometric loss used during training is:

        L_accuracy = (1 − λ_dssim) · L1(I_pred, I_gt)
                   + λ_dssim       · (1 − SSIM(I_pred, I_gt))

    Minimising L_accuracy is equivalent to maximising the expected
    log-likelihood  E_q[log p(D | θ)]  in the VFE decomposition.

    Parameters
    ----------
    img1, img2 : torch.Tensor
        Images to compare, shape ``(B, C, H, W)`` or ``(C, H, W)``.
        Values should lie in [0, 1].
    window_size : int, optional
        Side length of the Gaussian weighting window (default 11).
    size_average : bool, optional
        If True return a scalar; otherwise return a per-pixel map.

    Returns
    -------
    torch.Tensor
        SSIM value(s) in the range [−1, 1].
    """
    channel = img1.size(-3)  # works for both (B,C,H,W) and (C,H,W)

    # ── Build the Gaussian window on the correct device / dtype ──
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)
