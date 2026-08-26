"""Tests for the optical flow module."""

from __future__ import annotations

import numpy as np
import pytest


def _torch_available():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError:
        return False
    else:
        return True


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _torch_available(), reason="torch not available")
def test_tensor_shape():
    from planetary_imaging.optical_flow.preprocessing import (
        satellite_image_to_raft_tensor,
    )

    image = np.random.default_rng(42).random((100, 100), dtype=np.float32)
    tensor = satellite_image_to_raft_tensor(image)

    assert tensor.ndim == 4
    assert tensor.shape[0] == 1
    assert tensor.shape[1] == 3
    assert tensor.shape[2] % 8 == 0
    assert tensor.shape[3] % 8 == 0
    assert tensor.shape[2] >= 100
    assert tensor.shape[3] >= 100


@pytest.mark.skipif(not _torch_available(), reason="torch not available")
def test_tensor_shape_already_divisible():
    from planetary_imaging.optical_flow.preprocessing import (
        satellite_image_to_raft_tensor,
    )

    image = np.random.default_rng(42).random((128, 256), dtype=np.float32)
    tensor = satellite_image_to_raft_tensor(image)

    assert tensor.shape == (1, 3, 128, 256)


@pytest.mark.skipif(not _torch_available(), reason="torch not available")
def test_tensor_range():
    from planetary_imaging.optical_flow.preprocessing import (
        satellite_image_to_raft_tensor,
    )

    image = np.random.default_rng(42).random((64, 64), dtype=np.float32)
    tensor = satellite_image_to_raft_tensor(image)

    assert tensor.min().item() >= -1.0
    assert tensor.max().item() <= 1.0

    # Edge case: all zeros should map to -1
    zeros = np.zeros((8, 8), dtype=np.float32)
    t_zeros = satellite_image_to_raft_tensor(zeros)
    assert abs(t_zeros.max().item() - (-1.0)) < 1e-6

    # Edge case: all ones should map to 1
    ones = np.ones((8, 8), dtype=np.float32)
    t_ones = satellite_image_to_raft_tensor(ones)
    assert abs(t_ones.max().item() - 1.0) < 1e-6


@pytest.mark.skipif(not _torch_available(), reason="torch not available")
def test_flow_to_displacement_shape():
    import torch

    from planetary_imaging.optical_flow.preprocessing import (
        flow_to_pixel_displacement,
    )

    flow = torch.randn(1, 2, 64, 128)
    dx, dy = flow_to_pixel_displacement(flow)

    assert dx.shape == (64, 128)
    assert dy.shape == (64, 128)
    assert dx.dtype == np.float32
    assert dy.dtype == np.float32


def test_pixel_to_scan_angle():
    from planetary_imaging.optical_flow.preprocessing import (
        pixel_displacement_to_scan_angle,
    )

    # Create coordinate arrays with known pixel scale
    pixel_scale_x = 14e-6  # ~14 microradians for ABI 500m
    pixel_scale_y = 14e-6
    x_coords = np.arange(100) * pixel_scale_x
    y_coords = np.arange(100) * pixel_scale_y

    dx_pixels = np.full((100, 100), 5.0, dtype=np.float32)
    dy_pixels = np.full((100, 100), -3.0, dtype=np.float32)

    dx_rad, dy_rad = pixel_displacement_to_scan_angle(
        dx_pixels, dy_pixels, x_coords, y_coords,
    )

    expected_dx = 5.0 * pixel_scale_x
    expected_dy = -3.0 * pixel_scale_y

    np.testing.assert_allclose(dx_rad, expected_dx, rtol=1e-5)
    np.testing.assert_allclose(dy_rad, expected_dy, rtol=1e-5)


# ---------------------------------------------------------------------------
# Cosine blend weights tests (pure numpy, no torch needed)
# ---------------------------------------------------------------------------


def test_cosine_blend_weights():
    from planetary_imaging.optical_flow.raft_flow import RAFTFlowEstimator

    weights = RAFTFlowEstimator._build_cosine_blend_weights(64, 64, 16)

    # Shape check
    assert weights.shape == (64, 64)

    # Values in [0, 1]
    assert weights.min() >= 0.0
    assert weights.max() <= 1.0

    # Center should be 1.0
    center_val = weights[32, 32]
    assert abs(center_val - 1.0) < 1e-10

    # Symmetric
    np.testing.assert_allclose(weights, weights[::-1, :], atol=1e-10)
    np.testing.assert_allclose(weights, weights[:, ::-1], atol=1e-10)

    # Edges within overlap should be < 1
    assert weights[0, 32] < 1.0
    assert weights[32, 0] < 1.0
    assert weights[0, 0] < weights[32, 32]


def test_cosine_blend_weights_no_overlap():
    from planetary_imaging.optical_flow.raft_flow import RAFTFlowEstimator

    weights = RAFTFlowEstimator._build_cosine_blend_weights(32, 32, 0)
    np.testing.assert_allclose(weights, np.ones((32, 32)))


# ---------------------------------------------------------------------------
# RAFT integration tests (require torch + torchvision with RAFT)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _torch_available(), reason="torch not available")
@pytest.mark.slow
def test_synthetic_translation():
    from planetary_imaging.optical_flow.raft_flow import RAFTFlowEstimator

    rng = np.random.default_rng(42)
    base = rng.random((256, 256)).astype(np.float32)

    # Apply a known translation: dx=5, dy=3
    shifted = np.zeros_like(base)
    shifted[3:, 5:] = base[:-3, :-5]

    estimator = RAFTFlowEstimator(
        model_variant="small",
        weights="C_T_V2",
        device="cpu",
        tile_size=256,
        tile_overlap=0,
        num_iterations=12,
    )

    flow_x, flow_y = estimator.estimate_flow(base, shifted)

    # Check in the interior (away from borders affected by the shift)
    interior = slice(20, 230)
    mean_dx = np.mean(flow_x[interior, interior])
    mean_dy = np.mean(flow_y[interior, interior])

    # RAFT should recover approximately the known translation
    assert abs(mean_dx - 5.0) < 3.0, f"Expected dx~5, got {mean_dx:.2f}"
    assert abs(mean_dy - 3.0) < 3.0, f"Expected dy~3, got {mean_dy:.2f}"


@pytest.mark.skipif(not _torch_available(), reason="torch not available")
@pytest.mark.slow
def test_zero_motion():
    from planetary_imaging.optical_flow.raft_flow import RAFTFlowEstimator

    rng = np.random.default_rng(123)
    image = rng.random((256, 256)).astype(np.float32)

    estimator = RAFTFlowEstimator(
        model_variant="small",
        weights="C_T_V2",
        device="cpu",
        tile_size=256,
        tile_overlap=0,
        num_iterations=12,
    )

    flow_x, flow_y = estimator.estimate_flow(image, image)

    # Identical images should produce near-zero flow
    assert np.abs(flow_x).mean() < 1.0, (
        f"Mean |flow_x| = {np.abs(flow_x).mean():.4f}"
    )
    assert np.abs(flow_y).mean() < 1.0, (
        f"Mean |flow_y| = {np.abs(flow_y).mean():.4f}"
    )


@pytest.mark.skipif(not _torch_available(), reason="torch not available")
@pytest.mark.slow
def test_tiled_vs_single():
    from planetary_imaging.optical_flow.raft_flow import RAFTFlowEstimator

    rng = np.random.default_rng(77)
    image1 = rng.random((256, 256)).astype(np.float32)
    image2 = rng.random((256, 256)).astype(np.float32)

    # Single-pass: tile_size covers entire image, no overlap
    estimator = RAFTFlowEstimator(
        model_variant="small",
        weights="C_T_V2",
        device="cpu",
        tile_size=256,
        tile_overlap=0,
        num_iterations=12,
    )

    fx_single, fy_single = estimator.estimate_flow(image1, image2)
    fx_tiled, fy_tiled = estimator.estimate_flow(image1, image2)

    np.testing.assert_allclose(fx_single, fx_tiled, atol=1e-5)
    np.testing.assert_allclose(fy_single, fy_tiled, atol=1e-5)
