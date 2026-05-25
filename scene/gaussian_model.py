"""
scene/gaussian_model.py — Bayesian Gaussian Model with VFE Priors
=================================================================

This module implements the GaussianModel class: the core data structure that
holds all N 3D Gaussians representing a scene. Each Gaussian is parameterized
by position (μ), covariance (via scaling s and rotation q), opacity (α),
and appearance (spherical harmonic coefficients).

VARIATIONAL FREE ENERGY EXTENSION:
    In standard 3DGS, the Gaussians are optimized purely via photometric loss,
    with heuristic densification/pruning (clone, split, cull) controlling count.

    In our VFE formulation, we treat the Gaussian parameters as a Bayesian
    belief state θ and define PRIORS over key parameters:

        p(α) = Beta(α₀, β₀)           — opacity prior (sparsity)
        p(s) = LogNormal(μ_s, σ_s)     — scaling prior (compactness)

    The KL divergence KL[q(θ) || p(θ)] penalizes Gaussians that deviate
    from these sparse priors, naturally driving redundant Gaussians'
    opacities to zero WITHOUT heuristic intervention.

    F = -E_q[log p(D|θ)] + KL[q(θ) || p(θ)]
      = Photometric Loss + λ · (Opacity KL + Scale KL)
        ↑ ACCURACY          ↑ COMPLEXITY

References:
    - INRIA 3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023)
    - VBGS: Variational Bayes Gaussian Splatting (VERSES AI, 2026)
    - Horseshoe Splatting (ICLR 2026)
    - Friston, K. "The Free Energy Principle" (2010)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional

from utils.general_utils import (
    inverse_sigmoid,
    build_rotation,
    build_scaling_rotation,
    strip_symmetric,
    get_expon_lr_func,
    RGB2SH,
)


class GaussianModel:
    """
    A collection of N 3D Gaussians parameterizing a radiance field.

    Each Gaussian has 6 parameter groups:
        _xyz          : (N, 3)  — 3D position (mean μ)
        _features_dc  : (N, 1, 3) — DC spherical harmonic coefficient
        _features_rest : (N, K, 3) — higher-order SH coefficients
        _scaling      : (N, 3)  — log-space axis scales (activated via exp)
        _rotation     : (N, 4)  — quaternion rotation (activated via normalize)
        _opacity      : (N, 1)  — logit-space opacity (activated via sigmoid)

    VFE Extension Attributes:
        opacity_prior_alpha : float — Beta prior concentration₁ for opacity
        opacity_prior_beta  : float — Beta prior concentration₀ for opacity
        scale_prior_mu      : float — LogNormal prior mean for scaling
        scale_prior_sigma   : float — LogNormal prior std for scaling
        use_vfe_pruning     : bool  — If True, disable heuristic densification
    """

    def __init__(self, sh_degree: int):
        """
        Initialize an empty Gaussian model.

        Args:
            sh_degree: Maximum spherical harmonics degree (0-3).
                       Total SH coefficients per Gaussian = (sh_degree + 1)²
        """
        self.active_sh_degree: int = 0
        self.max_sh_degree: int = sh_degree

        # === CORE GAUSSIAN PARAMETERS (initially empty) ===
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)

        # === DENSIFICATION TRACKING (used in heuristic mode) ===
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)

        # === OPTIMIZER ===
        self.optimizer: Optional[torch.optim.Adam] = None
        self.percent_dense: float = 0
        self.spatial_lr_scale: float = 0

        # === VFE PRIOR HYPERPARAMETERS ===
        # These define p(θ) in the COMPLEXITY term: KL[q(θ) || p(θ)]
        #
        # Opacity prior: Beta(0.5, 5.0)
        #   - Mode at 0 (since α < 1), encouraging sparsity
        #   - Mean ≈ 0.091 — most Gaussians should be near-transparent
        #   - Interpretable as: "we believe a priori that scene points
        #     are transparent unless the data strongly says otherwise"
        self.opacity_prior_alpha: float = 0.5
        self.opacity_prior_beta: float = 5.0

        # Scaling prior: LogNormal(-3.0, 1.0)
        #   - Favors scales around exp(-3) ≈ 0.05
        #   - Penalizes massive ellipsoids (floaters) and tiny noise
        #   - Applied independently to each of 3 scale axes
        self.scale_prior_mu: float = -3.0
        self.scale_prior_sigma: float = 1.0

        # VFE mode flag
        self.use_vfe_pruning: bool = True

        # Set up activation functions
        self.setup_functions()

    def setup_functions(self):
        """
        Define activation functions that map raw (unconstrained) parameters
        to their physical domains.

        Mathematical mapping:
            opacity: R → (0, 1) via sigmoid    [for rendering alpha-compositing]
            scaling: R → (0, ∞) via exp        [for positive-definite covariance]
            rotation: R⁴ → S³ via normalize     [for valid rotation quaternion]
            covariance: (s, q) → Σ = L·Lᵀ      [for symmetric positive-definite]
        """

        def build_covariance_from_scaling_rotation(
            scaling: torch.Tensor,
            scaling_modifier: float,
            rotation: torch.Tensor
        ) -> torch.Tensor:
            """
            Build compact covariance representation from scaling and rotation.

            Covariance Σ = R · S · Sᵀ · Rᵀ where:
                S = diag(scaling_modifier * scaling)
                R = rotation_matrix(quaternion)
                L = R · S
                Σ = L · Lᵀ

            Returns upper-triangular elements (6 values per Gaussian).
            """
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        # Raw → activated parameter mappings
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize

    # =========================================================================
    # PROPERTIES — Activated parameter accessors
    # =========================================================================

    @property
    def get_scaling(self) -> torch.Tensor:
        """Activated scaling: s = exp(_scaling). Shape (N, 3)."""
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self) -> torch.Tensor:
        """Normalized quaternion: q = normalize(_rotation). Shape (N, 4)."""
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self) -> torch.Tensor:
        """3D position (no activation needed). Shape (N, 3)."""
        return self._xyz

    @property
    def get_features(self) -> torch.Tensor:
        """Concatenated SH features [DC | rest]. Shape (N, (sh_degree+1)², 3)."""
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_opacity(self) -> torch.Tensor:
        """Activated opacity: α = sigmoid(_opacity). Shape (N, 1)."""
        return self.opacity_activation(self._opacity)

    @property
    def get_num_gaussians(self) -> int:
        """Current number of Gaussians in the model."""
        return self._xyz.shape[0]

    # =========================================================================
    # INITIALIZATION
    # =========================================================================

    def create_from_pcd(self, pcd_points: np.ndarray, pcd_colors: np.ndarray,
                         spatial_lr_scale: float):
        """
        Initialize Gaussians from a Structure-from-Motion point cloud.

        This sets the initial "belief state" θ₀ in the VFE framework.
        The initial parameters are:
            - Position: directly from SfM points
            - Scale: log(sqrt(distance_to_nearest_neighbor)), isotropic
            - Rotation: identity quaternion [1, 0, 0, 0]
            - Opacity: inverse_sigmoid(0.1) ≈ -2.197 in logit space
            - Color: RGB → zeroth-order SH coefficient

        Args:
            pcd_points: (N, 3) array of 3D point positions
            pcd_colors: (N, 3) array of RGB colors in [0, 1]
            spatial_lr_scale: Spatial extent of the scene (for LR scaling)
        """
        self.spatial_lr_scale = spatial_lr_scale

        # Convert to CUDA tensors
        fused_point_cloud = torch.tensor(
            np.asarray(pcd_points), dtype=torch.float32, device="cuda"
        )
        fused_color = RGB2SH(
            torch.tensor(np.asarray(pcd_colors), dtype=torch.float32, device="cuda")
        )

        # Initialize SH features: DC from color, higher orders = 0
        num_points = fused_point_cloud.shape[0]
        features = torch.zeros(
            (num_points, 3, (self.max_sh_degree + 1) ** 2),
            dtype=torch.float32, device="cuda"
        )
        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0

        print(f"[VFE-GS] Initializing {num_points} Gaussians from point cloud")

        # === SCALE INITIALIZATION ===
        # Use pairwise distances to set initial scale.
        # Each Gaussian's scale = sqrt(distance_to_nearest_neighbor)
        # Stored in log-space: _scaling = log(sqrt(dist²))
        from utils.general_utils import compute_nearest_neighbor_dist
        dist2 = compute_nearest_neighbor_dist(fused_point_cloud)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)

        # === ROTATION INITIALIZATION ===
        # Identity quaternion: no rotation
        rots = torch.zeros((num_points, 4), dtype=torch.float32, device="cuda")
        rots[:, 0] = 1.0  # w=1, x=y=z=0

        # === OPACITY INITIALIZATION ===
        # Start at sigmoid⁻¹(0.1) ≈ -2.197
        # This is intentionally low — in VFE mode, the Beta prior will push
        # unnecessary Gaussians even lower, while useful ones will increase
        opacities = inverse_sigmoid(
            0.1 * torch.ones((num_points, 1), dtype=torch.float32, device="cuda")
        )

        # Register as learnable parameters
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(
            features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))

        # Initialize tracking tensors
        self.max_radii2D = torch.zeros(
            (num_points,), dtype=torch.float32, device="cuda"
        )

    # =========================================================================
    # OPTIMIZER SETUP
    # =========================================================================

    def training_setup(self, training_args):
        """
        Configure the Adam optimizer with per-parameter learning rates.

        The learning rates are tuned for the standard 3DGS pipeline:
            - Position: exponentially decaying (coarse-to-fine)
            - Opacity: relatively high (0.05) to allow quick adaptation
            - Scaling: moderate (0.005)
            - Rotation: low (0.001) for stability

        In VFE mode, these same LRs work because the VFE loss gradient
        naturally modulates the effective update magnitude per Gaussian.
        """
        self.percent_dense = training_args.percent_dense

        # Densification tracking (used even in VFE mode for monitoring)
        self.xyz_gradient_accum = torch.zeros(
            (self.get_xyz.shape[0], 1), device="cuda"
        )
        self.denom = torch.zeros(
            (self.get_xyz.shape[0], 1), device="cuda"
        )

        # Per-parameter learning rate groups
        param_groups = [
            {
                "params": [self._xyz],
                "lr": training_args.position_lr_init * self.spatial_lr_scale,
                "name": "xyz",
            },
            {
                "params": [self._features_dc],
                "lr": training_args.feature_lr,
                "name": "f_dc",
            },
            {
                "params": [self._features_rest],
                "lr": training_args.feature_lr / 20.0,
                "name": "f_rest",
            },
            {
                "params": [self._opacity],
                "lr": training_args.opacity_lr,
                "name": "opacity",
            },
            {
                "params": [self._scaling],
                "lr": training_args.scaling_lr,
                "name": "scaling",
            },
            {
                "params": [self._rotation],
                "lr": training_args.rotation_lr,
                "name": "rotation",
            },
        ]

        self.optimizer = torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)

        # Exponential learning rate schedule for positions
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps,
        )

        # Store VFE prior hyperparameters from training args
        self.opacity_prior_alpha = training_args.opacity_prior_alpha
        self.opacity_prior_beta = training_args.opacity_prior_beta
        self.scale_prior_mu = training_args.scale_prior_mu
        self.scale_prior_sigma = training_args.scale_prior_sigma
        self.use_vfe_pruning = training_args.use_vfe_pruning

    def update_learning_rate(self, iteration: int):
        """Update position learning rate using exponential decay schedule."""
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group["lr"] = lr
                return lr

    def oneupSHdegree(self):
        """Increment the active SH degree (up to max_sh_degree)."""
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    # =========================================================================
    # DENSIFICATION METHODS (DISABLED IN VFE MODE)
    # =========================================================================
    # These methods implement the original INRIA heuristic densification.
    # In VFE mode (use_vfe_pruning=True), they are bypassed entirely.
    # The VFE loss gradients handle pruning by driving opacity → 0.

    def densify_and_prune(
        self,
        max_grad: float,
        min_opacity: float,
        extent: float,
        max_screen_size: Optional[int],
    ):
        """
        HEURISTIC densification and pruning (DISABLED in VFE mode).

        In standard 3DGS:
            1. Clone small Gaussians with high positional gradients
            2. Split large Gaussians with high positional gradients
            3. Prune Gaussians with opacity < threshold or excessive size

        In VFE mode:
            This method is a no-op. Pruning occurs naturally via the
            KL divergence penalty driving opacity → 0 for redundant Gaussians.
            Periodic cleanup (garbage collection) handles memory reclamation.

        Args:
            max_grad: Gradient threshold for densification decisions
            min_opacity: Minimum opacity threshold for pruning
            extent: Scene spatial extent
            max_screen_size: Maximum allowed screen-space radius
        """
        if self.use_vfe_pruning:
            # === VFE MODE: No heuristic densification ===
            # The Free Energy Principle handles model complexity:
            #   - Redundant Gaussians → high KL, low accuracy contribution
            #   - Gradient from KL term pushes their opacity toward zero
            #   - Periodic cleanup removes near-zero Gaussians for efficiency
            return

        # === HEURISTIC MODE (standard INRIA pipeline) ===
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        # Pruning based on opacity threshold and size
        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = prune_mask | big_points_vs | big_points_ws
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

    def densify_and_clone(self, grads: torch.Tensor, grad_threshold: float,
                          scene_extent: float):
        """
        Clone Gaussians with high gradients but small scale.

        Logic: if ||∇_xyz L|| ≥ threshold AND max(scale) ≤ percent_dense × extent,
        then the Gaussian is under-reconstructing a region → duplicate it.

        DISABLED in VFE mode.
        """
        if self.use_vfe_pruning:
            return

        selected_pts_mask = torch.where(
            torch.norm(grads, dim=-1) >= grad_threshold, True, False
        )
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values
            <= self.percent_dense * scene_extent,
        )

        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacity = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest,
            new_opacity, new_scaling, new_rotation,
        )

    def densify_and_split(self, grads: torch.Tensor, grad_threshold: float,
                          scene_extent: float, N: int = 2):
        """
        Split large Gaussians with high gradients into N smaller children.

        Logic: if ||∇_xyz L|| ≥ threshold AND max(scale) > percent_dense × extent,
        then the Gaussian is too large → split into N children with:
            - Positions: sampled from N(parent_pos, parent_scale) in local frame
            - Scales: parent_scale / (0.8 × N)  (children are smaller)
            - Other params: cloned from parent

        DISABLED in VFE mode.
        """
        if self.use_vfe_pruning:
            return

        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points,), device="cuda")
        padded_grad[: grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(
            padded_grad >= grad_threshold, True, False
        )
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values
            > self.percent_dense * scene_extent,
        )

        # Generate N children per selected Gaussian
        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = (
            torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1)
            + self.get_xyz[selected_pts_mask].repeat(N, 1)
        )
        new_scaling = self.scaling_inverse_activation(
            self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N)
        )
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest,
            new_opacity, new_scaling, new_rotation,
        )

        # Prune the original (parent) Gaussians
        prune_filter = torch.cat(
            (
                selected_pts_mask,
                torch.zeros(
                    N * selected_pts_mask.sum(), device="cuda", dtype=bool
                ),
            )
        )
        self.prune_points(prune_filter)

    def reset_opacity(self):
        """
        Reset all opacities to max(current, 0.01) in activated space.

        Standard 3DGS uses this periodically to force Gaussians to
        "re-prove" their worth. DISABLED in VFE mode since the
        KL penalty continuously evaluates each Gaussian's value.
        """
        if self.use_vfe_pruning:
            return

        opacities_new = self.inverse_opacity_activation(
            torch.min(
                self.get_opacity,
                torch.ones_like(self.get_opacity) * 0.01,
            )
        )
        optimizable_tensors = self.replace_tensor_to_optimizer(
            opacities_new, "opacity"
        )
        self._opacity = optimizable_tensors["opacity"]

    # =========================================================================
    # VFE CLEANUP — GARBAGE COLLECTION
    # =========================================================================

    def vfe_cleanup(self, opacity_threshold: float = 1e-4) -> int:
        """
        Remove Gaussians whose opacity has been driven below threshold by VFE.

        This is NOT heuristic pruning — it is garbage collection of Gaussians
        that the VFE optimization has already determined are redundant
        (their complexity cost exceeds their accuracy contribution).

        In Free Energy terms: these Gaussians have reached a fixed point
        where ∂F/∂α ≈ 0 with α ≈ 0, meaning they carry zero information
        about the scene.

        Args:
            opacity_threshold: Remove Gaussians with sigmoid(_opacity) < this value

        Returns:
            Number of Gaussians removed
        """
        cleanup_mask = (self.get_opacity < opacity_threshold).squeeze()
        num_removed = cleanup_mask.sum().item()

        if num_removed > 0:
            self.prune_points(cleanup_mask)
            print(
                f"[VFE-GS] Garbage collected {num_removed} dead Gaussians "
                f"(opacity < {opacity_threshold}). "
                f"Remaining: {self.get_num_gaussians}"
            )

        return num_removed

    # =========================================================================
    # INTERNAL HELPERS
    # =========================================================================

    def densification_postfix(
        self, new_xyz, new_features_dc, new_features_rest,
        new_opacity, new_scaling, new_rotation,
    ):
        """Append new Gaussians to the model and update optimizer state."""
        tensors_dict = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacity,
            "scaling": new_scaling,
            "rotation": new_rotation,
        }

        optimizable_tensors = self.cat_tensors_to_optimizer(tensors_dict)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        # Extend tracking tensors
        self.xyz_gradient_accum = torch.zeros(
            (self.get_xyz.shape[0], 1), device="cuda"
        )
        self.denom = torch.zeros(
            (self.get_xyz.shape[0], 1), device="cuda"
        )
        self.max_radii2D = torch.zeros(
            (self.get_xyz.shape[0],), device="cuda"
        )

    def prune_points(self, mask: torch.Tensor):
        """
        Remove Gaussians where mask is True.

        Updates optimizer state to maintain momentum for surviving Gaussians.
        """
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        # Prune tracking tensors
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def _prune_optimizer(self, mask: torch.Tensor) -> dict:
        """
        Prune optimizer state (parameters + Adam momentum) for removed Gaussians.

        Args:
            mask: Boolean mask of Gaussians to KEEP (True = keep, False = remove)

        Returns:
            Dict mapping parameter names to pruned nn.Parameter tensors
        """
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                # Prune Adam momentum states
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                # Create new parameter with pruned data
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    group["params"][0][mask].requires_grad_(True)
                )
                self.optimizer.state[group["params"][0]] = stored_state
            else:
                group["params"][0] = nn.Parameter(
                    group["params"][0][mask].requires_grad_(True)
                )

            optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def cat_tensors_to_optimizer(self, tensors_dict: dict) -> dict:
        """
        Concatenate new Gaussian tensors to existing optimizer state.

        Extends Adam momentum states (exp_avg, exp_avg_sq) with zeros
        for the new Gaussians.
        """
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] not in tensors_dict:
                continue

            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group["params"][0], None)

            if stored_state is not None:
                # Extend Adam momentum with zeros for new parameters
                stored_state["exp_avg"] = torch.cat(
                    (stored_state["exp_avg"], torch.zeros_like(extension_tensor)),
                    dim=0,
                )
                stored_state["exp_avg_sq"] = torch.cat(
                    (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)),
                    dim=0,
                )

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    torch.cat(
                        (group["params"][0], extension_tensor), dim=0
                    ).requires_grad_(True)
                )
                self.optimizer.state[group["params"][0]] = stored_state
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat(
                        (group["params"][0], extension_tensor), dim=0
                    ).requires_grad_(True)
                )

            optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def replace_tensor_to_optimizer(self, tensor: torch.Tensor, name: str) -> dict:
        """Replace a parameter tensor in the optimizer (used by reset_opacity)."""
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group["params"][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                    del self.optimizer.state[group["params"][0]]
                    group["params"][0] = nn.Parameter(
                        tensor.requires_grad_(True)
                    )
                    self.optimizer.state[group["params"][0]] = stored_state
                else:
                    group["params"][0] = nn.Parameter(
                        tensor.requires_grad_(True)
                    )

                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def add_densification_stats(
        self, viewspace_point_tensor: torch.Tensor, update_filter: torch.Tensor
    ):
        """
        Accumulate screen-space position gradients for densification decisions.

        Records ||∂L/∂(x_screen, y_screen)||₂ for each visible Gaussian.
        In VFE mode, this data is still collected for monitoring/diagnostics
        but is not used for clone/split decisions.
        """
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True
        )
        self.denom[update_filter] += 1

    # =========================================================================
    # SERIALIZATION
    # =========================================================================

    def capture(self) -> tuple:
        """Capture model state for checkpointing."""
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )

    def restore(self, model_args: tuple, training_args):
        """Restore model state from a checkpoint."""
        (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            opt_dict,
            self.spatial_lr_scale,
        ) = model_args
        self.training_setup(training_args)
        self.optimizer.load_state_dict(opt_dict)
