# VFE-Augmented 3D Gaussian Splatting
## Active Inference for Probabilistic Scene Pruning

> Replacing heuristic densification/pruning in 3D Gaussian Splatting with
> **Variational Free Energy (VFE)** optimization, grounded in Karl Friston's
> Free Energy Principle.

---

## Theoretical Foundation

Standard 3DGS uses hand-crafted heuristics to manage Gaussian count:
- **Clone** small Gaussians with high positional gradients
- **Split** large Gaussians with high positional gradients
- **Cull** Gaussians with opacity below a hard threshold
- **Reset** all opacities periodically to force re-competition

We replace all of these with a **single principled objective** — minimizing
Variational Free Energy:

```
F = Accuracy + λ · Complexity
  = Photometric Loss + λ · KL[q(θ) || p(θ)]
```

Where:
- **Accuracy** = `(1 - λ_dssim) · L1 + λ_dssim · (1 - SSIM)` — how well the render matches ground truth
- **Complexity** = KL divergence from sparse priors — how far Gaussian parameters deviate from "default" beliefs

By minimizing F, Gaussians that contribute little to photometric accuracy but carry high complexity cost will have their **opacities naturally driven to zero** by gradient flow — achieving **probabilistic self-pruning**.

### Priors

| Parameter | Prior | Effect |
|-----------|-------|--------|
| Opacity α | **Beta(0.5, 5.0)** | Mode at 0 — Gaussians are transparent by default |
| Scale s | **LogNormal(-3, 1)** | Favors compact ellipsoids, penalizes floaters |

### Lambda Warmup

The KL weight `λ_kl` ramps linearly from 0 to its target over the first 3000 iterations,
preventing premature pruning before Gaussians have learned useful representations.

---

## Architecture

```
GaussianSplatActiveInference/
├── train.py                     # VFE training loop
├── arguments/
│   └── __init__.py              # Hyperparameters (standard + VFE)
├── scene/
│   ├── __init__.py              # Scene class (cameras, point cloud)
│   └── gaussian_model.py        # GaussianModel with priors + gated heuristics
├── utils/
│   ├── __init__.py              # Package init
│   ├── loss_utils.py            # Photometric losses (ACCURACY term)
│   ├── bayesian_utils.py        # KL divergence (COMPLEXITY term)
│   └── general_utils.py         # Math helpers (quaternions, SH, etc.)
└── tests/
    └── test_bayesian_utils.py   # Unit tests for KL module
```

---

## Key Files

### `utils/bayesian_utils.py` — The Complexity Term
The mathematical core. Implements:
- `compute_kl_opacity()` — Beta prior on sigmoid(opacity), using softplus for numerical stability
- `compute_kl_scaling()` — LogNormal prior on exp(scaling), with Jacobian correction
- `compute_total_kl_divergence()` — Mean-reduced weighted combination (scene-size independent)
- `get_lambda_kl()` — Linear warmup schedule

### `scene/gaussian_model.py` — Bayesian Gaussian Model
Extended from INRIA's GaussianModel with:
- Prior hyperparameters stored as attributes
- `vfe_cleanup()` — garbage collection of dead Gaussians (not heuristic pruning)
- `densify_and_prune()` / `densify_and_clone()` / `densify_and_split()` — gated by `use_vfe_pruning` flag

### `train.py` — VFE Training Loop
The main loop computes:
```python
# ACCURACY: How well do we explain the data?
photometric_loss = (1 - λ_dssim) * L1 + λ_dssim * (1 - SSIM)

# COMPLEXITY: How far have we drifted from sparse priors?
kl_divergence, kl_details = compute_total_kl_divergence(
    gaussians._opacity, gaussians._scaling, ...
)

# VARIATIONAL FREE ENERGY
vfe_loss = photometric_loss + get_lambda_kl(iteration) * kl_divergence
```

---

## Usage

### VFE Mode (default)
```bash
python train.py --source_path <dataset> --model_path <output> \
    --use_vfe_pruning \
    --lambda_kl 0.01 \
    --kl_warmup_iterations 3000 \
    --opacity_prior_alpha 0.5 \
    --opacity_prior_beta 5.0
```

### Heuristic Baseline (standard 3DGS)
```bash
python train.py --source_path <dataset> --model_path <output> \
    --no-use_vfe_pruning
```

### Run Tests
```bash
python -m pytest tests/ -v
```

---

## VFE Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_vfe_pruning` | `True` | Enable VFE mode (disable heuristics) |
| `lambda_kl` | `0.01` | KL divergence weight (λ in F = Acc + λ·KL) |
| `kl_warmup_iterations` | `3000` | Linear warmup iterations for λ_kl |
| `opacity_prior_alpha` | `0.5` | Beta prior α₀ (< 1 → sparsity) |
| `opacity_prior_beta` | `5.0` | Beta prior β₀ (> 1 → penalize high opacity) |
| `scale_prior_mu` | `-3.0` | LogNormal prior μ₀ (log-space center) |
| `scale_prior_sigma` | `1.0` | LogNormal prior σ₀ (log-space spread) |
| `opacity_kl_weight` | `1.0` | Relative weight of opacity KL |
| `scale_kl_weight` | `1.0` | Relative weight of scale KL |
| `vfe_cleanup_interval` | `1000` | Garbage collection frequency |
| `vfe_cleanup_threshold` | `1e-4` | Opacity below which to remove |

---

## References

1. **Kerbl et al.** "3D Gaussian Splatting for Real-Time Radiance Field Rendering" (SIGGRAPH 2023) — Baseline pipeline
2. **Friston, K.** "The Free-Energy Principle: A Unified Brain Theory?" (2010) — F = Accuracy + Complexity
3. **VBGS** "Variational Bayes Gaussian Splatting" (VERSES AI, 2026) — Conjugate priors for 3D Gaussians
4. **Horseshoe Splatting** (ICLR 2026) — Structured sparsity via statistical priors on Gaussian parameters
5. **Bowman et al.** "Generating Sentences from a Continuous Space" (2016) — KL annealing strategy

---

## License

This project extends the [INRIA 3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) codebase.
Please refer to their license for usage terms.
