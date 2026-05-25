"""
arguments/__init__.py — Hyperparameter Management for VFE-Augmented 3D Gaussian Splatting
=========================================================================================

This module manages all training hyperparameters via argparse, using a dynamic
ParamGroup metaclass that auto-registers class attributes as command-line arguments.

VFE EXTENSION:
    We extend the standard INRIA OptimizationParams with Variational Free Energy
    hyperparameters that control the COMPLEXITY term of the VFE objective:

        F = Accuracy + λ · Complexity
          = Photometric Loss + λ_kl · KL[q(θ) || p(θ)]

    New parameters control:
    - Prior distribution shapes (Beta for opacity, LogNormal for scaling)
    - KL divergence weighting (λ_kl) and warmup schedule
    - VFE cleanup (garbage collection of near-zero opacity Gaussians)

References:
    - Friston, K. "The Free Energy Principle" (2010)
    - VBGS: Variational Bayes Gaussian Splatting (2026)
    - Horseshoe Splatting, ICLR 2026
"""

import argparse
from argparse import Namespace


class ParamGroup:
    """
    Base class that automatically registers class attributes as argparse arguments.

    Usage:
        Subclass ParamGroup and define default values as class-level attributes
        in __init__ BEFORE calling super().__init__(). Attributes prefixed with '_'
        get a shorthand flag (e.g., self._source_path → --source_path / -s).
    """

    def __init__(self, parser: argparse.ArgumentParser, name: str, sentinel: bool = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            # Skip private/dunder attributes
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]

            t = type(value)
            # Handle boolean flags specially
            if t == bool:
                group.add_argument(
                    "--" + key,
                    ("-" + key[0:2]) if shorthand else [],
                    default=value,
                    action="store_true" if not value else "store_false",
                )
            else:
                group.add_argument(
                    "--" + key,
                    ("-" + key[0:2]) if shorthand else [],
                    default=value,
                    type=t,
                )

        self._group_name = name

    def extract(self, args: Namespace) -> "ParamGroup":
        """Extract this group's values from a parsed Namespace into self."""
        group = ParamGroup.__new__(type(self))
        for key, value in vars(args).items():
            # Try to set on our object if we have the attribute
            clean_key = key
            if hasattr(self, "_" + key):
                clean_key = "_" + key
            if hasattr(self, clean_key):
                setattr(group, clean_key, value)
        return group


# =============================================================================
# MODEL PARAMETERS
# =============================================================================
class ModelParams(ParamGroup):
    """
    Parameters defining the scene model structure.

    Attributes:
        sh_degree: Maximum spherical harmonics degree (0-3).
                   Higher = better view-dependent effects, more memory.
        source_path: Path to COLMAP/NeRF dataset.
        model_path: Output directory for trained model.
        images: Subdirectory name for training images.
        resolution: Image resolution (-1 = auto).
        white_background: Use white background (True for some datasets).
        data_device: Device for data storage ('cuda' or 'cpu').
        eval: If True, hold out test cameras for evaluation.
    """

    def __init__(self, parser: argparse.ArgumentParser, sentinel: bool = False):
        self.sh_degree: int = 3
        self._source_path: str = ""
        self._model_path: str = ""
        self._images: str = "images"
        self._resolution: int = -1
        self._white_background: bool = False
        self.data_device: str = "cuda"
        self.eval: bool = False
        super().__init__(parser, "Loading Parameters", sentinel)


# =============================================================================
# OPTIMIZATION PARAMETERS (with VFE extensions)
# =============================================================================
class OptimizationParams(ParamGroup):
    """
    Training optimization hyperparameters, extended with VFE controls.

    Standard INRIA parameters control the photometric ACCURACY term.
    VFE parameters (prefixed with descriptive names) control the COMPLEXITY term.

    VFE Loss Equation:
        F = (1 - λ_dssim) · L1 + λ_dssim · (1 - SSIM)     ← Accuracy
            + λ_kl · KL[q(θ) || p(θ)]                       ← Complexity

    The complexity term decomposes into:
        KL = w_opacity · KL_opacity + w_scale · KL_scale

    Where:
        KL_opacity = -log p(sigmoid(o) | Beta(α₀, β₀))      per Gaussian
        KL_scale   = -log p(exp(r) | LogNormal(μ₀, σ₀))     per Gaussian, per axis
    """

    def __init__(self, parser: argparse.ArgumentParser):
        # =====================================================================
        # STANDARD 3DGS TRAINING PARAMETERS (ACCURACY TERM)
        # =====================================================================
        self.iterations: int = 30_000
        self.position_lr_init: float = 0.00016
        self.position_lr_final: float = 0.0000016
        self.position_lr_delay_mult: float = 0.01
        self.position_lr_max_steps: int = 30_000
        self.feature_lr: float = 0.0025
        self.opacity_lr: float = 0.05
        self.scaling_lr: float = 0.005
        self.rotation_lr: float = 0.001

        # Photometric loss mixing: L = (1 - λ_dssim) · L1 + λ_dssim · D-SSIM
        self.lambda_dssim: float = 0.2

        # =====================================================================
        # HEURISTIC DENSIFICATION PARAMETERS (DISABLED IN VFE MODE)
        # These are retained for backward compatibility but gated by use_vfe_pruning
        # =====================================================================
        self.percent_dense: float = 0.01
        self.densification_interval: int = 100
        self.opacity_reset_interval: int = 3000
        self.densify_from_iter: int = 500
        self.densify_until_iter: int = 15_000
        self.densify_grad_threshold: float = 0.0002

        # =====================================================================
        # VFE MODE TOGGLE
        # =====================================================================
        # When True: disable heuristic densify_and_prune, enable KL complexity loss
        # When False: use standard INRIA pipeline (for comparison baselines)
        self.use_vfe_pruning: bool = True

        # =====================================================================
        # VFE COMPLEXITY TERM — KL DIVERGENCE WEIGHT (λ_kl)
        # =====================================================================
        # This is the λ in: VFE = Accuracy + λ · KL
        # Higher values = more aggressive pruning, sparser scenes
        # Lower values  = denser scenes, closer to standard 3DGS
        self.lambda_kl: float = 0.01

        # Linear warmup: λ_kl ramps from 0 → lambda_kl over this many iterations
        # Prevents premature pruning before Gaussians learn useful representations
        # Motivated by the "annealing" strategy in variational inference literature
        self.kl_warmup_iterations: int = 3000

        # =====================================================================
        # VFE OPACITY PRIOR — Beta(α₀, β₀)
        # =====================================================================
        # Beta(0.5, 5.0) has:
        #   mode = 0 (since α₀ < 1), mean ≈ 0.091
        #   This strongly penalizes high-opacity Gaussians, enforcing sparsity.
        #
        # Interpretation (Free Energy Principle):
        #   The prior encodes our "belief" that most Gaussians should be transparent.
        #   Only those that significantly reduce photometric surprise (accuracy)
        #   will accumulate enough gradient to overcome the opacity penalty.
        #
        # References:
        #   - Horseshoe Splatting (ICLR 2026): structured sparsity via priors
        #   - VBGS: conjugate Beta-Bernoulli for mixture weights
        self.opacity_prior_alpha: float = 0.5
        self.opacity_prior_beta: float = 5.0

        # =====================================================================
        # VFE SCALING PRIOR — LogNormal(μ₀, σ₀)
        # =====================================================================
        # LogNormal(-3.0, 1.0) applied to exp(raw_scaling):
        #   This favors scales around exp(-3) ≈ 0.05 in world units.
        #   Penalizes both massive ellipsoids (floaters) and extremely tiny ones.
        #
        # Since 3DGS stores scaling in log-space (raw_scaling = log(scale)),
        # this is equivalent to a Normal(-3, 1) prior on raw_scaling.
        #
        # References:
        #   - Horseshoe Splatting: Log-Normal as practical IW approximation
        #   - VBGS: Inverse-Wishart prior on covariance (we simplify to per-axis)
        self.scale_prior_mu: float = -3.0
        self.scale_prior_sigma: float = 1.0

        # =====================================================================
        # VFE KL COMPONENT WEIGHTS
        # =====================================================================
        # Relative weighting between opacity and scale KL terms.
        # These allow fine-grained control over which "belief axis" is penalized more.
        self.opacity_kl_weight: float = 1.0
        self.scale_kl_weight: float = 1.0

        # =====================================================================
        # VFE CLEANUP — GARBAGE COLLECTION OF DEAD GAUSSIANS
        # =====================================================================
        # Even though VFE drives opacity → 0, we periodically remove
        # near-zero Gaussians to free GPU memory and speed up rasterization.
        # This is NOT heuristic pruning — it's garbage collection of already-dead Gaussians.
        self.vfe_cleanup_interval: int = 1000
        self.vfe_cleanup_threshold: float = 1e-4  # opacity below this → remove

        super().__init__(parser, "Optimization Parameters")


# =============================================================================
# PIPELINE PARAMETERS
# =============================================================================
class PipelineParams(ParamGroup):
    """
    Parameters controlling the rendering pipeline.

    Attributes:
        convert_SHs_python: If True, compute SH → RGB in Python (slower, for debugging).
        compute_cov3D_python: If True, compute 3D covariance in Python (slower, for debugging).
        debug: Enable debug mode in rasterizer.
    """

    def __init__(self, parser: argparse.ArgumentParser):
        self.convert_SHs_python: bool = False
        self.compute_cov3D_python: bool = False
        self.debug: bool = False
        super().__init__(parser, "Pipeline Parameters")
