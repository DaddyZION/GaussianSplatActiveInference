"""
utils — Utility package for VFE-based 3D Gaussian Splatting.

This package provides loss functions, Bayesian utilities, and general
mathematical helpers used throughout the Gaussian Splatting Active Inference
pipeline. The loss functions correspond to the *Accuracy* term of the
Variational Free Energy (VFE), while the Bayesian utilities provide the
*Complexity* (KL divergence) term.

Variational Free Energy:
    F = -E_q[ln p(y|θ)]  +  KL[q(θ) || p(θ)]
        ^^^^^^^^^^^^^^^^     ^^^^^^^^^^^^^^^^^^^^
        Accuracy (losses)    Complexity (bayesian_utils)
"""

from utils.loss_utils import l1_loss, l2_loss, ssim
from utils.bayesian_utils import compute_total_kl_divergence
