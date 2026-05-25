"""
Tests for utils/bayesian_utils.py — KL divergence module.

Validates:
  1. Output shapes
  2. Gradient flow (backward produces non-None, non-zero grads)
  3. Numerical correctness against hand-computed values
  4. Edge cases (large/small inputs, boundary iterations)
  5. Mean-reduction independence from N
"""

import math
import sys
import os

import torch
import torch.nn.functional as F

# ── Make the project root importable ────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.bayesian_utils import (
    compute_kl_opacity,
    compute_kl_scaling,
    compute_total_kl_divergence,
    get_lambda_kl,
)


# ═══════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════

def _assert_close(actual: float, expected: float, tol: float = 1e-5, msg: str = "") -> None:
    diff = abs(actual - expected)
    assert diff < tol, f"{msg}: expected {expected}, got {actual}, diff {diff} > tol {tol}"


# ═══════════════════════════════════════════════════════════════════════
#  1. compute_kl_opacity
# ═══════════════════════════════════════════════════════════════════════

def test_kl_opacity_shape() -> None:
    """Output shape must match input shape (N, 1)."""
    raw = torch.randn(100, 1)
    kl = compute_kl_opacity(raw)
    assert kl.shape == (100, 1), f"Expected (100, 1), got {kl.shape}"
    print("  ✓ test_kl_opacity_shape")


def test_kl_opacity_gradient_flow() -> None:
    """Backward must produce non-None, non-zero gradients on raw_opacity."""
    raw = torch.randn(50, 1, requires_grad=True)
    kl = compute_kl_opacity(raw)
    loss = kl.sum()
    loss.backward()
    assert raw.grad is not None, "Gradient is None"
    assert raw.grad.abs().sum().item() > 0.0, "Gradient is all zeros"
    print("  ✓ test_kl_opacity_gradient_flow")


def test_kl_opacity_manual_value() -> None:
    """Hand-check against manual computation for a single Gaussian."""
    o = torch.tensor([[2.0]])  # raw opacity
    a0, b0 = 0.5, 5.0

    # Manual: (a0-1)*softplus(-o) + (b0-1)*softplus(o) + log B(a0, b0)
    sp_neg = F.softplus(-o).item()
    sp_pos = F.softplus(o).item()
    log_beta = (
        math.lgamma(a0) + math.lgamma(b0) - math.lgamma(a0 + b0)
    )
    expected = (a0 - 1.0) * sp_neg + (b0 - 1.0) * sp_pos + log_beta

    actual = compute_kl_opacity(o, alpha_prior=a0, beta_prior=b0).item()
    _assert_close(actual, expected, tol=1e-5, msg="kl_opacity manual check")
    print("  ✓ test_kl_opacity_manual_value")


def test_kl_opacity_sparsity_direction() -> None:
    """With Beta(0.5, 5.0) the KL should be higher for high opacity (large o)."""
    low_opacity = torch.tensor([[-5.0]])   # σ(−5) ≈ 0.007
    high_opacity = torch.tensor([[5.0]])    # σ(5) ≈ 0.993
    kl_low = compute_kl_opacity(low_opacity).item()
    kl_high = compute_kl_opacity(high_opacity).item()
    assert kl_high > kl_low, (
        f"Sparsity prior should penalise high opacity more: "
        f"kl_high={kl_high:.4f} vs kl_low={kl_low:.4f}"
    )
    print("  ✓ test_kl_opacity_sparsity_direction")


# ═══════════════════════════════════════════════════════════════════════
#  2. compute_kl_scaling
# ═══════════════════════════════════════════════════════════════════════

def test_kl_scaling_shape() -> None:
    """Output shape must be (N, 1) — summed over the 3 axes."""
    raw = torch.randn(80, 3)
    kl = compute_kl_scaling(raw)
    assert kl.shape == (80, 1), f"Expected (80, 1), got {kl.shape}"
    print("  ✓ test_kl_scaling_shape")


def test_kl_scaling_gradient_flow() -> None:
    """Backward must produce non-None, non-zero gradients on raw_scaling."""
    raw = torch.randn(40, 3, requires_grad=True)
    kl = compute_kl_scaling(raw)
    loss = kl.sum()
    loss.backward()
    assert raw.grad is not None, "Gradient is None"
    assert raw.grad.abs().sum().item() > 0.0, "Gradient is all zeros"
    print("  ✓ test_kl_scaling_gradient_flow")


def test_kl_scaling_manual_value() -> None:
    """Hand-check for a single Gaussian with identical axes."""
    r = torch.tensor([[1.0, 1.0, 1.0]])  # raw scaling
    mu0, sigma0 = -3.0, 1.0

    # Per axis: log(sigma0) + 0.5*log(2π) + r + (r - mu0)^2 / (2*sigma0^2)
    const = math.log(sigma0) + 0.5 * math.log(2.0 * math.pi)
    per_axis = const + 1.0 + (1.0 - (-3.0)) ** 2 / (2.0 * 1.0 ** 2)
    expected = 3.0 * per_axis  # sum over 3 axes

    actual = compute_kl_scaling(r, mu_prior=mu0, sigma_prior=sigma0).item()
    _assert_close(actual, expected, tol=1e-5, msg="kl_scaling manual check")
    print("  ✓ test_kl_scaling_manual_value")


def test_kl_scaling_minimum_near_prior_mean() -> None:
    """KL should be minimised near r = μ₀ (not exactly, because of the Jacobian)."""
    # Scan a range and verify the minimum is near mu_prior
    mu0, sigma0 = -3.0, 1.0
    r_vals = torch.linspace(-6.0, 2.0, 200).unsqueeze(1).expand(-1, 3)
    kl = compute_kl_scaling(r_vals, mu_prior=mu0, sigma_prior=sigma0)  # (200, 1)
    min_idx = kl.argmin().item()
    r_at_min = r_vals[min_idx, 0].item()
    # The minimum of const + r + (r-mu0)^2/(2*sigma0^2) is at r = mu0 - sigma0^2
    # d/dr [r + (r-mu0)^2/(2*sigma0^2)] = 1 + (r-mu0)/sigma0^2 = 0
    # => r* = mu0 - sigma0^2 = -3 - 1 = -4
    expected_min = mu0 - sigma0 ** 2
    assert abs(r_at_min - expected_min) < 0.2, (
        f"Expected minimum near r={expected_min}, got r={r_at_min:.3f}"
    )
    print("  ✓ test_kl_scaling_minimum_near_prior_mean")


# ═══════════════════════════════════════════════════════════════════════
#  3. compute_total_kl_divergence
# ═══════════════════════════════════════════════════════════════════════

def test_total_kl_returns_scalar_and_dict() -> None:
    """Total KL must return a scalar tensor and a dict with 3 keys."""
    raw_o = torch.randn(60, 1, requires_grad=True)
    raw_s = torch.randn(60, 3, requires_grad=True)
    kl_total, kl_details = compute_total_kl_divergence(raw_o, raw_s)

    assert kl_total.dim() == 0, f"kl_total should be scalar, got dim={kl_total.dim()}"
    assert set(kl_details.keys()) == {"kl_opacity_mean", "kl_scaling_mean", "kl_total"}, (
        f"Unexpected keys: {kl_details.keys()}"
    )
    print("  ✓ test_total_kl_returns_scalar_and_dict")


def test_total_kl_gradient_flow_both_params() -> None:
    """Backward on kl_total must produce gradients for BOTH raw_opacity and raw_scaling."""
    raw_o = torch.randn(30, 1, requires_grad=True)
    raw_s = torch.randn(30, 3, requires_grad=True)
    kl_total, _ = compute_total_kl_divergence(raw_o, raw_s)
    kl_total.backward()

    assert raw_o.grad is not None, "raw_opacity gradient is None"
    assert raw_o.grad.abs().sum().item() > 0.0, "raw_opacity gradient is all zeros"
    assert raw_s.grad is not None, "raw_scaling gradient is None"
    assert raw_s.grad.abs().sum().item() > 0.0, "raw_scaling gradient is all zeros"
    print("  ✓ test_total_kl_gradient_flow_both_params")


def test_total_kl_mean_reduction_invariant() -> None:
    """
    Mean-reduced KL should be approximately the same regardless of N,
    given the same distribution of raw parameters.
    """
    torch.manual_seed(42)
    raw_o_small = torch.randn(50, 1)
    raw_s_small = torch.randn(50, 3)
    # Repeat to simulate a larger scene with the same parameter distribution
    raw_o_large = raw_o_small.repeat(10, 1)   # 500
    raw_s_large = raw_s_small.repeat(10, 1)   # 500

    _, d_small = compute_total_kl_divergence(raw_o_small, raw_s_small)
    _, d_large = compute_total_kl_divergence(raw_o_large, raw_s_large)

    _assert_close(
        d_small["kl_total"], d_large["kl_total"], tol=1e-4,
        msg="Mean-reduced KL should be invariant to N"
    )
    print("  ✓ test_total_kl_mean_reduction_invariant")


def test_total_kl_weight_scaling() -> None:
    """Doubling opacity_kl_weight should roughly double the opacity contribution."""
    raw_o = torch.randn(40, 1)
    raw_s = torch.zeros(40, 3)  # zeros to minimise scaling contribution variance

    _, d1 = compute_total_kl_divergence(raw_o, raw_s, opacity_kl_weight=1.0, scale_kl_weight=0.0)
    _, d2 = compute_total_kl_divergence(raw_o, raw_s, opacity_kl_weight=2.0, scale_kl_weight=0.0)

    _assert_close(
        d2["kl_total"], 2.0 * d1["kl_total"], tol=1e-4,
        msg="Doubling opacity weight should double total KL (with scale_kl_weight=0)"
    )
    print("  ✓ test_total_kl_weight_scaling")


# ═══════════════════════════════════════════════════════════════════════
#  4. get_lambda_kl
# ═══════════════════════════════════════════════════════════════════════

def test_lambda_kl_negative_iteration() -> None:
    """Negative iteration must return 0.0."""
    assert get_lambda_kl(-1, lambda_kl_max=0.01, warmup_iterations=1000) == 0.0
    assert get_lambda_kl(-100, lambda_kl_max=0.01, warmup_iterations=1000) == 0.0
    print("  ✓ test_lambda_kl_negative_iteration")


def test_lambda_kl_zero_iteration() -> None:
    """Iteration 0 should return 0.0 (start of ramp)."""
    val = get_lambda_kl(0, lambda_kl_max=0.01, warmup_iterations=1000)
    _assert_close(val, 0.0, tol=1e-10, msg="lambda at iteration 0")
    print("  ✓ test_lambda_kl_zero_iteration")


def test_lambda_kl_midpoint() -> None:
    """At the midpoint of warmup, λ should be λ_max / 2."""
    val = get_lambda_kl(500, lambda_kl_max=0.01, warmup_iterations=1000)
    _assert_close(val, 0.005, tol=1e-10, msg="lambda at midpoint")
    print("  ✓ test_lambda_kl_midpoint")


def test_lambda_kl_at_warmup_end() -> None:
    """At the exact warmup end, λ should equal λ_max."""
    val = get_lambda_kl(1000, lambda_kl_max=0.01, warmup_iterations=1000)
    _assert_close(val, 0.01, tol=1e-10, msg="lambda at warmup end")
    print("  ✓ test_lambda_kl_at_warmup_end")


def test_lambda_kl_beyond_warmup() -> None:
    """After warmup, λ should stay at λ_max."""
    val = get_lambda_kl(5000, lambda_kl_max=0.01, warmup_iterations=1000)
    _assert_close(val, 0.01, tol=1e-10, msg="lambda beyond warmup")
    print("  ✓ test_lambda_kl_beyond_warmup")


def test_lambda_kl_monotonic() -> None:
    """λ must be monotonically non-decreasing."""
    max_lam = 0.01
    warmup = 1000
    prev = 0.0
    for t in range(0, 2000, 10):
        curr = get_lambda_kl(t, lambda_kl_max=max_lam, warmup_iterations=warmup)
        assert curr >= prev - 1e-12, f"Non-monotonic at t={t}: {curr} < {prev}"
        prev = curr
    print("  ✓ test_lambda_kl_monotonic")


# ═══════════════════════════════════════════════════════════════════════
#  5. Numerical stability edge cases
# ═══════════════════════════════════════════════════════════════════════

def test_kl_opacity_extreme_values() -> None:
    """KL should not produce inf/nan for extreme raw opacity values."""
    extreme = torch.tensor([[-100.0], [-50.0], [0.0], [50.0], [100.0]])
    kl = compute_kl_opacity(extreme)
    assert torch.isfinite(kl).all(), f"Non-finite KL for extreme inputs: {kl}"
    print("  ✓ test_kl_opacity_extreme_values")


def test_kl_scaling_extreme_values() -> None:
    """KL should not produce inf/nan for extreme raw scaling values."""
    extreme = torch.tensor([
        [-100.0, -100.0, -100.0],
        [0.0, 0.0, 0.0],
        [100.0, 100.0, 100.0],
    ])
    kl = compute_kl_scaling(extreme)
    assert torch.isfinite(kl).all(), f"Non-finite KL for extreme inputs: {kl}"
    print("  ✓ test_kl_scaling_extreme_values")


def test_kl_opacity_gradient_extreme_values() -> None:
    """Gradients should be finite even for extreme inputs."""
    extreme = torch.tensor([[-50.0], [0.0], [50.0]], requires_grad=True)
    kl = compute_kl_opacity(extreme)
    kl.sum().backward()
    assert extreme.grad is not None, "Gradient is None"
    assert torch.isfinite(extreme.grad).all(), f"Non-finite gradients: {extreme.grad}"
    print("  ✓ test_kl_opacity_gradient_extreme_values")


# ═══════════════════════════════════════════════════════════════════════
#  Runner
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("  bayesian_utils.py — KL Divergence Module Tests")
    print("=" * 65)

    tests = [
        # Opacity KL
        ("compute_kl_opacity", [
            test_kl_opacity_shape,
            test_kl_opacity_gradient_flow,
            test_kl_opacity_manual_value,
            test_kl_opacity_sparsity_direction,
            test_kl_opacity_extreme_values,
            test_kl_opacity_gradient_extreme_values,
        ]),
        # Scaling KL
        ("compute_kl_scaling", [
            test_kl_scaling_shape,
            test_kl_scaling_gradient_flow,
            test_kl_scaling_manual_value,
            test_kl_scaling_minimum_near_prior_mean,
            test_kl_scaling_extreme_values,
        ]),
        # Total KL
        ("compute_total_kl_divergence", [
            test_total_kl_returns_scalar_and_dict,
            test_total_kl_gradient_flow_both_params,
            test_total_kl_mean_reduction_invariant,
            test_total_kl_weight_scaling,
        ]),
        # Lambda schedule
        ("get_lambda_kl", [
            test_lambda_kl_negative_iteration,
            test_lambda_kl_zero_iteration,
            test_lambda_kl_midpoint,
            test_lambda_kl_at_warmup_end,
            test_lambda_kl_beyond_warmup,
            test_lambda_kl_monotonic,
        ]),
    ]

    total, passed, failed = 0, 0, 0
    for group_name, group_tests in tests:
        print(f"\n── {group_name} ──")
        for test_fn in group_tests:
            total += 1
            try:
                test_fn()
                passed += 1
            except Exception as e:
                failed += 1
                print(f"  ✗ {test_fn.__name__}: {e}")

    print(f"\n{'=' * 65}")
    print(f"  Results: {passed}/{total} passed, {failed} failed")
    print(f"{'=' * 65}\n")
    sys.exit(1 if failed > 0 else 0)
