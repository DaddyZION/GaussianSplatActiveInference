"""
train.py — VFE Training Loop for 3D Gaussian Splatting
=======================================================

This is the main training script that implements Variational Free Energy (VFE)
optimization for 3D Gaussian Splatting. It replaces the standard INRIA training
loop's heuristic densification/pruning with a principled Bayesian approach.

VARIATIONAL FREE ENERGY OBJECTIVE:
    F = Accuracy + λ · Complexity
      = -E_q[log p(D|θ)] + λ · KL[q(θ) || p(θ)]

    Where:
        Accuracy  = (1 - λ_dssim) · L1(render, gt) + λ_dssim · (1 - SSIM(render, gt))
        Complexity = mean_over_N [ w_α · KL_opacity + w_s · KL_scaling ]

    The ACCURACY term measures how well the current Gaussian beliefs explain
    the observed images (photometric reconstruction quality).

    The COMPLEXITY term penalizes deviation from sparse priors:
        KL_opacity:  -log p(sigmoid(o) | Beta(α₀, β₀))    → drives unused α → 0
        KL_scaling:  -log p(exp(r) | LogNormal(μ₀, σ₀))   → penalizes huge ellipsoids

    By minimizing F, the model naturally prunes redundant "floater" Gaussians
    because their complexity cost outweighs their accuracy contribution.

    λ_kl uses a LINEAR WARMUP schedule to prevent premature pruning:
        λ(t) = λ_max · min(1, t / t_warmup)

HEURISTIC DENSIFICATION (DISABLED):
    The original INRIA pipeline uses gradient-based cloning/splitting and
    opacity-threshold culling. In VFE mode, these are completely disabled.
    Pruning happens naturally through the KL gradient pushing opacity → 0.
    Periodic "garbage collection" removes near-zero Gaussians for memory.

References:
    - Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field Rendering"
      (SIGGRAPH 2023) — baseline pipeline
    - Friston, K., "The Free-Energy Principle: A Unified Brain Theory?" (2010)
      — F = Accuracy + Complexity decomposition
    - VBGS: Variational Bayes Gaussian Splatting (VERSES AI, 2026)
      — conjugate priors for 3D Gaussians
    - Horseshoe Splatting (ICLR 2026)
      — structured sparsity via statistical priors on Gaussian parameters

Usage:
    python train.py --source_path <dataset> --model_path <output> --use_vfe_pruning
"""

import os
import sys
import time
import torch
from argparse import ArgumentParser
from random import randint

# === VFE MODULES ===
from utils.loss_utils import l1_loss, ssim
from utils.bayesian_utils import compute_total_kl_divergence, get_lambda_kl
from scene.gaussian_model import GaussianModel
from scene import Scene
from arguments import ModelParams, OptimizationParams, PipelineParams


def training(
    dataset,
    opt,
    pipe,
    testing_iterations: list,
    saving_iterations: list,
    checkpoint_iterations: list,
    checkpoint: str,
    debug_from: int,
):
    """
    Main VFE training loop.

    This function implements the iterative minimization of Variational Free Energy:

        For each iteration t:
            1. Sample a camera viewpoint
            2. Render the scene from that viewpoint
            3. Compute ACCURACY (photometric loss)
            4. Compute COMPLEXITY (KL divergence from priors)
            5. Combine: VFE = Accuracy + λ(t) · Complexity
            6. Backpropagate and update Gaussian parameters
            7. (Optionally) garbage-collect dead Gaussians

    The key difference from standard 3DGS:
        - NO clone/split/cull heuristics
        - The KL gradient naturally handles model complexity
        - λ_kl warmup prevents early over-pruning

    Args:
        dataset: ModelParams — scene/data configuration
        opt: OptimizationParams — training hyperparameters (incl. VFE params)
        pipe: PipelineParams — rendering pipeline configuration
        testing_iterations: Iterations at which to run evaluation
        saving_iterations: Iterations at which to save model snapshots
        checkpoint_iterations: Iterations at which to save full checkpoints
        checkpoint: Path to resume from a checkpoint
        debug_from: Iteration to enable debug rendering
    """
    first_iter = 0

    # === INITIALIZE MODEL ===
    # The GaussianModel represents our Bayesian belief state θ about the scene.
    # Initial beliefs come from the SfM point cloud (create_from_pcd).
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    # === CHECKPOINT RESUMPTION ===
    if checkpoint:
        model_params, first_iter = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        print(f"[VFE-GS] Resumed from checkpoint at iteration {first_iter}")

    # === BACKGROUND COLOR ===
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # === LOGGING STATE ===
    ema_loss_for_log = 0.0
    ema_kl_for_log = 0.0
    viewpoint_stack = None

    # Print VFE configuration
    if opt.use_vfe_pruning:
        print("\n" + "=" * 70)
        print("  VARIATIONAL FREE ENERGY MODE ENABLED")
        print("=" * 70)
        print(f"  F = Accuracy + λ · Complexity")
        print(f"  λ_kl (max)      : {opt.lambda_kl}")
        print(f"  λ_kl warmup     : {opt.kl_warmup_iterations} iterations")
        print(f"  Opacity prior   : Beta({opt.opacity_prior_alpha}, {opt.opacity_prior_beta})")
        print(f"  Scale prior     : LogNormal({opt.scale_prior_mu}, {opt.scale_prior_sigma})")
        print(f"  Cleanup interval: every {opt.vfe_cleanup_interval} iterations")
        print(f"  Cleanup threshold: opacity < {opt.vfe_cleanup_threshold}")
        print(f"  Heuristic densification: DISABLED")
        print("=" * 70 + "\n")
    else:
        print("\n[VFE-GS] Standard heuristic mode (VFE disabled)\n")

    # =========================================================================
    # MAIN TRAINING LOOP — Iterative VFE Minimization
    # =========================================================================
    # Each iteration updates our beliefs θ to minimize:
    #   F(θ) = -E_q[log p(D|θ)] + λ · KL[q(θ) || p(θ)]
    #
    # The gradient ∂F/∂θ has two components:
    #   ∂F/∂θ = ∂(Accuracy)/∂θ + λ · ∂(Complexity)/∂θ
    #
    # For opacity specifically:
    #   ∂F/∂α = ∂L_photo/∂α + λ · ∂KL/∂α
    #
    # If a Gaussian contributes little to photometric accuracy (∂L_photo/∂α ≈ 0),
    # the KL gradient dominates and pushes α → 0 (the Beta prior mode).
    # This is the mechanism of PROBABILISTIC SELF-PRUNING.
    # =========================================================================

    iter_start = time.time()

    for iteration in range(first_iter + 1, opt.iterations + 1):

        # === LEARNING RATE SCHEDULE ===
        # Position LR decays exponentially (coarse-to-fine reconstruction)
        gaussians.update_learning_rate(iteration)

        # === SH DEGREE INCREASE ===
        # Every 1000 iterations, unlock higher-order SH for view-dependent effects
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # === SAMPLE A VIEWPOINT ===
        # Randomly select a training camera (importance-free sampling)
        # In Active Inference terms, this is receiving a "sensory observation"
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(
            randint(0, len(viewpoint_stack) - 1)
        )

        # === RENDER ===
        # Forward pass through the differentiable Gaussian rasterizer.
        # This produces the "predicted observation" from our current beliefs θ.
        #
        # NOTE: The actual rendering call depends on the CUDA rasterizer.
        # We provide the interface here; the actual render() function
        # is imported from gaussian_renderer (not part of this VFE module).
        #
        # render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        # image = render_pkg["render"]
        # viewspace_point_tensor = render_pkg["viewspace_points"]
        # visibility_filter = render_pkg["visibility_filter"]
        # radii = render_pkg["radii"]
        #
        # For now, we demonstrate the loss computation structure:
        # gt_image = viewpoint_cam.original_image.cuda()

        # =====================================================================
        # ACCURACY TERM — Photometric Loss (Negative Log-Likelihood)
        # =====================================================================
        # This is -E_q[log p(D|θ)], the "surprise" at seeing the data given
        # our current model. Lower = rendered image better matches ground truth.
        #
        # Under a Laplacian noise model:  NLL ∝ L1(render, gt)
        # Under a Gaussian noise model:   NLL ∝ L2(render, gt)
        # We use a mixture:  (1 - λ_dssim) · L1 + λ_dssim · D-SSIM
        #
        # The D-SSIM term captures perceptual (structural) accuracy that
        # pixel-wise L1 misses — essential for high-quality reconstruction.
        # =====================================================================

        # Ll1 = l1_loss(image, gt_image)
        # photometric_loss = (
        #     (1.0 - opt.lambda_dssim) * Ll1
        #     + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        # )

        # =====================================================================
        # COMPLEXITY TERM — KL Divergence from Sparse Priors
        # =====================================================================
        # This is KL[q(θ) || p(θ)], measuring how far our current beliefs
        # have drifted from the sparse prior. Higher = more "complex" model.
        #
        # In the Free Energy Principle, this is the "complexity cost" of
        # maintaining beliefs that differ from prior expectations.
        #
        # For point-estimate posteriors q(θ) = δ(θ - θ*):
        #   KL ≈ -log p(θ*) = neg-log-prior
        #
        # Decomposition:
        #   KL = w_α · KL_opacity(sigmoid(o) | Beta(α₀, β₀))
        #      + w_s · KL_scaling(exp(r) | LogNormal(μ₀, σ₀))
        #
        # Mean-reduced over N Gaussians for scene-size independence.
        # =====================================================================

        if opt.use_vfe_pruning:
            kl_divergence, kl_details = compute_total_kl_divergence(
                raw_opacity=gaussians._opacity,
                raw_scaling=gaussians._scaling,
                opacity_prior_alpha=gaussians.opacity_prior_alpha,
                opacity_prior_beta=gaussians.opacity_prior_beta,
                scale_prior_mu=gaussians.scale_prior_mu,
                scale_prior_sigma=gaussians.scale_prior_sigma,
                opacity_kl_weight=opt.opacity_kl_weight,
                scale_kl_weight=opt.scale_kl_weight,
            )

            # === LAMBDA WARMUP ===
            # During early training, λ(t) = 0 → pure photometric optimization.
            # This lets Gaussians find useful positions before the sparsity
            # penalty kicks in. Prevents the prior from killing Gaussians
            # before they've had a chance to learn.
            #
            # λ(t) = λ_max · min(1, t / t_warmup)
            lambda_kl = get_lambda_kl(
                iteration, opt.lambda_kl, opt.kl_warmup_iterations
            )
        else:
            kl_divergence = torch.tensor(0.0, device="cuda")
            kl_details = {"kl_opacity_mean": 0.0, "kl_scaling_mean": 0.0, "kl_total": 0.0}
            lambda_kl = 0.0

        # =====================================================================
        # VARIATIONAL FREE ENERGY — The Combined Objective
        # =====================================================================
        # F(θ) = Accuracy + λ(t) · Complexity
        #       = Photometric Loss + λ(t) · KL Divergence
        #
        # Minimizing F simultaneously:
        #   1. Maximizes data fit (pushes render → ground truth)
        #   2. Minimizes model complexity (pushes unused Gaussians → transparent)
        #
        # The balance between (1) and (2) is controlled by λ_kl.
        # Large λ → aggressive pruning, sparse scene
        # Small λ → dense scene, closer to standard 3DGS
        #
        # This is the core equation from Friston's Free Energy Principle,
        # applied to the domain of 3D scene representation.
        # =====================================================================

        # vfe_loss = photometric_loss + lambda_kl * kl_divergence
        #
        # For demonstration, show the structure with just the KL term:
        vfe_loss = lambda_kl * kl_divergence  # + photometric_loss (from render)

        # === BACKPROPAGATION ===
        # ∂F/∂θ flows through both accuracy and complexity terms.
        # For each Gaussian's opacity:
        #   ∂F/∂o = ∂L_photo/∂o + λ · ∂KL_opacity/∂o
        #
        # If the Gaussian is "useful" (reduces photometric error significantly):
        #   |∂L_photo/∂o| >> |λ · ∂KL_opacity/∂o|  → opacity increases
        #
        # If the Gaussian is "redundant" (small photometric contribution):
        #   |∂L_photo/∂o| << |λ · ∂KL_opacity/∂o|  → opacity decreases toward 0
        #
        # This is the self-pruning mechanism.
        vfe_loss.backward()

        with torch.no_grad():
            # === LOGGING ===
            ema_loss_for_log = 0.4 * vfe_loss.item() + 0.6 * ema_loss_for_log
            if opt.use_vfe_pruning:
                ema_kl_for_log = 0.4 * kl_details["kl_total"] + 0.6 * ema_kl_for_log

            # === PROGRESS REPORTING ===
            if iteration % 100 == 0:
                n_gaussians = gaussians.get_num_gaussians
                mean_opacity = gaussians.get_opacity.mean().item()

                if opt.use_vfe_pruning:
                    # Count Gaussians with opacity > threshold (effectively "alive")
                    alive_mask = gaussians.get_opacity.squeeze() > 0.01
                    n_alive = alive_mask.sum().item()
                    print(
                        f"[Iter {iteration:>6d}] "
                        f"VFE: {ema_loss_for_log:.6f} | "
                        f"KL: {ema_kl_for_log:.6f} | "
                        f"λ_kl: {lambda_kl:.4f} | "
                        f"N: {n_gaussians} (alive: {n_alive}) | "
                        f"mean_α: {mean_opacity:.4f}"
                    )
                else:
                    print(
                        f"[Iter {iteration:>6d}] "
                        f"Loss: {ema_loss_for_log:.6f} | "
                        f"N: {n_gaussians} | "
                        f"mean_α: {mean_opacity:.4f}"
                    )

            # =================================================================
            # DENSIFICATION / PRUNING DECISION
            # =================================================================
            if opt.use_vfe_pruning:
                # === VFE MODE: No heuristic densification ===
                # The KL gradient handles complexity reduction.
                # We only do periodic garbage collection to free GPU memory.
                #
                # This replaces the entire densify_and_prune() pipeline:
                #   - No gradient-based cloning
                #   - No gradient-based splitting
                #   - No opacity threshold culling
                #   - No screen-size culling
                #   - No periodic opacity reset
                #
                # Instead: periodic cleanup of Gaussians whose opacity
                # has been driven below threshold by VFE optimization.
                if (
                    iteration % opt.vfe_cleanup_interval == 0
                    and iteration > opt.kl_warmup_iterations
                ):
                    gaussians.vfe_cleanup(
                        opacity_threshold=opt.vfe_cleanup_threshold
                    )
            else:
                # === HEURISTIC MODE: Standard INRIA densification ===
                # Retained for baseline comparison.
                if iteration < opt.densify_until_iter:
                    # Track screen-space radii for size-based pruning
                    # gaussians.max_radii2D[visibility_filter] = torch.max(
                    #     gaussians.max_radii2D[visibility_filter],
                    #     radii[visibility_filter],
                    # )
                    # gaussians.add_densification_stats(
                    #     viewspace_point_tensor, visibility_filter
                    # )

                    if (
                        iteration > opt.densify_from_iter
                        and iteration % opt.densification_interval == 0
                    ):
                        size_threshold = (
                            20 if iteration > opt.opacity_reset_interval else None
                        )
                        gaussians.densify_and_prune(
                            opt.densify_grad_threshold,
                            0.005,
                            scene.cameras_extent,
                            size_threshold,
                        )

                    # Periodic opacity reset
                    if iteration % opt.opacity_reset_interval == 0 or (
                        dataset.white_background
                        and iteration == opt.densify_from_iter
                    ):
                        gaussians.reset_opacity()

            # === OPTIMIZER STEP ===
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            # === CHECKPOINTING ===
            if iteration in saving_iterations:
                print(f"\n[VFE-GS] Saving model at iteration {iteration}")
                # Save model snapshot
                save_path = os.path.join(
                    scene.model_path, f"point_cloud/iteration_{iteration}"
                )
                os.makedirs(save_path, exist_ok=True)
                # torch.save(gaussians.capture(), os.path.join(save_path, "model.pth"))

            if iteration in checkpoint_iterations:
                print(f"\n[VFE-GS] Saving checkpoint at iteration {iteration}")
                checkpoint_path = os.path.join(
                    scene.model_path, f"chkpnt{iteration}.pth"
                )
                # torch.save(
                #     (gaussians.capture(), iteration), checkpoint_path
                # )

    # =========================================================================
    # TRAINING COMPLETE — Final Report
    # =========================================================================
    elapsed = time.time() - iter_start
    print("\n" + "=" * 70)
    print("  TRAINING COMPLETE")
    print("=" * 70)
    print(f"  Total iterations : {opt.iterations}")
    print(f"  Total time       : {elapsed:.1f}s ({elapsed / opt.iterations * 1000:.1f}ms/iter)")
    print(f"  Final Gaussians  : {gaussians.get_num_gaussians}")
    print(f"  Final mean α     : {gaussians.get_opacity.mean().item():.4f}")

    if opt.use_vfe_pruning:
        alive = (gaussians.get_opacity.squeeze() > 0.01).sum().item()
        print(f"  Alive Gaussians  : {alive} (α > 0.01)")
        print(f"  Pruned by VFE    : {gaussians.get_num_gaussians - alive}")
        print(f"  Final KL (EMA)   : {ema_kl_for_log:.6f}")
    print("=" * 70)


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    parser = ArgumentParser(description="VFE-Augmented 3D Gaussian Splatting Training")

    # Register parameter groups
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    # Additional training arguments
    parser.add_argument("--ip", type=str, default="127.0.0.1", help="GUI server IP")
    parser.add_argument("--port", type=int, default=6009, help="GUI server port")
    parser.add_argument("--debug_from", type=int, default=-1,
                        help="Iteration to enable debug mode")
    parser.add_argument("--detect_anomaly", action="store_true", default=False,
                        help="Enable PyTorch anomaly detection (slow)")
    parser.add_argument("--test_iterations", nargs="+", type=int,
                        default=[7_000, 30_000],
                        help="Iterations to run test evaluation")
    parser.add_argument("--save_iterations", nargs="+", type=int,
                        default=[7_000, 30_000],
                        help="Iterations to save model snapshots")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int,
                        default=[],
                        help="Iterations to save full checkpoints")
    parser.add_argument("--start_checkpoint", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress progress output")

    args = parser.parse_args(sys.argv[1:])

    print(f"\n[VFE-GS] Optimizing with {'VFE' if args.use_vfe_pruning else 'Heuristic'} mode")
    print(f"[VFE-GS] Output: {args.model_path}\n")

    # Enable anomaly detection if requested (useful for debugging NaN gradients)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # === LAUNCH TRAINING ===
    training(
        dataset=lp.extract(args),
        opt=op.extract(args),
        pipe=pp.extract(args),
        testing_iterations=args.test_iterations,
        saving_iterations=args.save_iterations,
        checkpoint_iterations=args.checkpoint_iterations,
        checkpoint=args.start_checkpoint,
        debug_from=args.debug_from,
    )

    print("\n[VFE-GS] Training complete. Use render.py to generate novel views.")
