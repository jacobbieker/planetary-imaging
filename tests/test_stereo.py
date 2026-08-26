"""Tests for the five-state geometric stereo wind solver."""

from __future__ import annotations

import numpy as np

from planetary_imaging.stereo.geometry import (
    compute_motion_jacobian,
    compute_parallax_jacobian,
)
from planetary_imaging.stereo.solver import (
    DisparityMeasurement,
    build_design_matrix,
    build_observation_vector,
    build_weight_matrix,
    solve_stereo_wind,
    solve_wls_pixelwise,
)

# Test grid: 10x10, lat 25-35N, lon -100 to -110E
# Satellites: GOES-East at -75.2, GOES-West at -137.2
SAT_LON_A = -75.2
SAT_LON_B = -137.2
H, W = 10, 10
LAT = np.linspace(25.0, 35.0, H)[:, np.newaxis] * np.ones((1, W))
LON = np.linspace(-100.0, -110.0, W)[np.newaxis, :] * np.ones((H, 1))


class TestParallaxJacobian:
    def test_near_zero_at_subsatellite(self):
        """Parallax Jacobian should be near zero directly below the satellite."""
        dxdh, dydh = compute_parallax_jacobian(0.0, SAT_LON_A, SAT_LON_A)
        # At sub-satellite point, parallax should be very small
        assert abs(dxdh) < 1e-12
        assert abs(dydh) < 1e-12

    def test_parallax_increases_toward_limb(self):
        """Parallax magnitude should increase with distance from sub-satellite point."""
        # Near sub-satellite
        dxdh_near, dydh_near = compute_parallax_jacobian(10.0, SAT_LON_A, SAT_LON_A)
        mag_near = np.sqrt(dxdh_near**2 + dydh_near**2)

        # Farther from sub-satellite
        dxdh_far, dydh_far = compute_parallax_jacobian(40.0, SAT_LON_A, SAT_LON_A)
        mag_far = np.sqrt(dxdh_far**2 + dydh_far**2)

        assert mag_far > mag_near

    def test_parallax_jacobian_array(self):
        """Parallax Jacobian should work with arrays."""
        dxdh, dydh = compute_parallax_jacobian(LAT, LON, SAT_LON_A)
        assert dxdh.shape == (H, W)
        assert dydh.shape == (H, W)


class TestMotionJacobian:
    def test_motion_jacobian_nonzero(self):
        """Motion Jacobian should be nonzero for typical locations."""
        dxde, dxdn, dyde, dydn = compute_motion_jacobian(30.0, -100.0, SAT_LON_A)
        assert abs(dxde) > 0
        assert abs(dydn) > 0

    def test_motion_jacobian_array(self):
        """Motion Jacobian should work with arrays."""
        dxde, dxdn, dyde, dydn = compute_motion_jacobian(LAT, LON, SAT_LON_A)
        assert dxde.shape == (H, W)


class TestPureParallaxRecovery:
    def test_pure_parallax(self):
        """Recover h=5000m with u=v=0 from synthetic cross-satellite disparities."""
        h_true = 5000.0
        u_true = 0.0
        v_true = 0.0
        dx_off_true = 0.0
        dy_off_true = 0.0
        dt = 600.0  # 10 min

        # Build design matrix
        design = build_design_matrix(
            LAT, LON, _make_measurements((H, W), dt), SAT_LON_A, SAT_LON_B,
        )

        x_true = np.zeros((H, W, 5))
        x_true[..., 0] = h_true

        obs = np.einsum("...ki,...i->...k", design, x_true)
        measurements = _obs_to_measurements(obs, dt)
        weights = build_weight_matrix(measurements)

        x_hat, _, _ = solve_wls_pixelwise(design, obs, weights)

        np.testing.assert_allclose(x_hat[..., 0], h_true, atol=1.0)
        np.testing.assert_allclose(x_hat[..., 1], u_true, atol=0.01)
        np.testing.assert_allclose(x_hat[..., 2], v_true, atol=0.01)


class TestPureMotionRecovery:
    def test_pure_motion(self):
        """Recover u=10, v=5 m/s with h=0 from synthetic same-satellite disparities."""
        h_true = 0.0
        u_true = 10.0
        v_true = 5.0
        dt = 600.0

        design = build_design_matrix(
            LAT, LON, _make_measurements((H, W), dt), SAT_LON_A, SAT_LON_B,
        )

        x_true = np.zeros((H, W, 5))
        x_true[..., 1] = u_true
        x_true[..., 2] = v_true

        obs = np.einsum("...ki,...i->...k", design, x_true)
        measurements = _obs_to_measurements(obs, dt)
        weights = build_weight_matrix(measurements)

        x_hat, _, _ = solve_wls_pixelwise(design, obs, weights)

        np.testing.assert_allclose(x_hat[..., 1], u_true, atol=0.1)
        np.testing.assert_allclose(x_hat[..., 2], v_true, atol=0.1)


class TestCombinedRecovery:
    def test_combined_five_state(self):
        """Recover all five states simultaneously."""
        h_true = 8000.0
        u_true = 15.0
        v_true = -8.0
        dx_off_true = 1e-6
        dy_off_true = -0.5e-6
        dt = 600.0

        design = build_design_matrix(
            LAT, LON, _make_measurements((H, W), dt), SAT_LON_A, SAT_LON_B,
        )

        x_true = np.zeros((H, W, 5))
        x_true[..., 0] = h_true
        x_true[..., 1] = u_true
        x_true[..., 2] = v_true
        x_true[..., 3] = dx_off_true
        x_true[..., 4] = dy_off_true

        obs = np.einsum("...ki,...i->...k", design, x_true)
        measurements = _obs_to_measurements(obs, dt)
        weights = build_weight_matrix(measurements)

        x_hat, _, _ = solve_wls_pixelwise(design, obs, weights)

        np.testing.assert_allclose(x_hat[..., 0], h_true, atol=1.0)
        np.testing.assert_allclose(x_hat[..., 1], u_true, atol=0.1)
        np.testing.assert_allclose(x_hat[..., 2], v_true, atol=0.1)
        np.testing.assert_allclose(x_hat[..., 3], dx_off_true, atol=1e-9)
        np.testing.assert_allclose(x_hat[..., 4], dy_off_true, atol=1e-9)


class TestRoundTrip:
    def test_round_trip_machine_precision(self):
        """y = H @ x_true -> x_hat should match x_true to near machine precision."""
        h_true = 3000.0
        u_true = 7.0
        v_true = -3.0
        dx_off_true = 2e-7
        dy_off_true = -1e-7
        dt = 600.0

        design = build_design_matrix(
            LAT, LON, _make_measurements((H, W), dt), SAT_LON_A, SAT_LON_B,
        )

        x_true = np.zeros((H, W, 5))
        x_true[..., 0] = h_true
        x_true[..., 1] = u_true
        x_true[..., 2] = v_true
        x_true[..., 3] = dx_off_true
        x_true[..., 4] = dy_off_true

        obs = np.einsum("...ki,...i->...k", design, x_true)
        measurements = _obs_to_measurements(obs, dt)
        weights = build_weight_matrix(measurements)

        x_hat, _, residual = solve_wls_pixelwise(design, obs, weights)

        # Machine precision round-trip
        np.testing.assert_allclose(x_hat, x_true, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(residual, 0.0, atol=1e-15)


class TestNoiseScaling:
    def test_noise_scaling(self):
        """Uncertainty should scale with noise level."""
        dt = 600.0
        design = build_design_matrix(
            LAT, LON, _make_measurements((H, W), dt), SAT_LON_A, SAT_LON_B,
        )

        x_true = np.zeros((H, W, 5))
        x_true[..., 0] = 5000.0
        x_true[..., 1] = 10.0
        x_true[..., 2] = 5.0

        obs_clean = np.einsum("...ki,...i->...k", design, x_true)

        rng = np.random.default_rng(42)
        noise_low = rng.normal(0, 1e-7, obs_clean.shape)
        noise_high = rng.normal(0, 1e-6, obs_clean.shape)

        meas_low = _obs_to_measurements(obs_clean + noise_low, dt)
        meas_high = _obs_to_measurements(obs_clean + noise_high, dt)

        x_low, _, res_low = solve_wls_pixelwise(
            design, build_observation_vector(meas_low), build_weight_matrix(meas_low),
        )
        x_high, _, res_high = solve_wls_pixelwise(
            design, build_observation_vector(meas_high), build_weight_matrix(meas_high),
        )

        # Higher noise -> higher residuals
        assert np.mean(res_high) > np.mean(res_low)

        # Higher noise -> larger state errors
        err_low = np.mean(np.abs(x_low[..., 0] - 5000.0))
        err_high = np.mean(np.abs(x_high[..., 0] - 5000.0))
        assert err_high > err_low


class TestChiSquaredRejection:
    def test_outlier_rejection(self):
        """Chi-squared QC should reject pixels with large residuals."""
        dt = 600.0
        measurements = _make_measurements((H, W), dt)

        design = build_design_matrix(LAT, LON, measurements, SAT_LON_A, SAT_LON_B)

        x_true = np.zeros((H, W, 5))
        x_true[..., 0] = 5000.0
        x_true[..., 1] = 10.0
        x_true[..., 2] = 5.0

        obs = np.einsum("...ki,...i->...k", design, x_true)

        # Corrupt one pixel heavily
        obs[5, 5, :] += 1e-3

        # Create measurements from corrupted obs
        meas_corrupted = _obs_to_measurements(obs, dt)

        result = solve_stereo_wind(
            LAT, LON, meas_corrupted, SAT_LON_A, SAT_LON_B,
            chi2_threshold=1e-10,  # Very strict threshold
        )

        # The corrupted pixel should be flagged
        assert not result.valid_mask[5, 5]
        # Most other pixels should be valid (they have zero residual)
        assert result.valid_mask[0, 0]


class TestDesignMatrixShape:
    def test_shape_four_measurements(self):
        """Design matrix shape should be (H, W, 8, 5) for 4 measurements."""
        measurements = [
            DisparityMeasurement(
                dx=np.zeros((H, W)), dy=np.zeros((H, W)),
                dt_seconds=600.0, is_cross_satellite=(i >= 2), weight=1.0,
            )
            for i in range(4)
        ]
        design = build_design_matrix(LAT, LON, measurements, SAT_LON_A, SAT_LON_B)
        assert design.shape == (H, W, 8, 5)


# --- Helper functions ---


def _make_measurements(
    shape: tuple[int, int],
    dt: float,
) -> list[DisparityMeasurement]:
    """Create a standard set of 4 placeholder measurements for testing.

    Returns 2 same-satellite (temporal) + 2 cross-satellite measurements,
    all with zero disparity. The actual observation values are synthesised
    from the design matrix in each test.
    """
    return [
        DisparityMeasurement(
            dx=np.zeros(shape), dy=np.zeros(shape),
            dt_seconds=dt, is_cross_satellite=False, weight=1.0,
        ),
        DisparityMeasurement(
            dx=np.zeros(shape), dy=np.zeros(shape),
            dt_seconds=2 * dt, is_cross_satellite=False, weight=1.0,
        ),
        DisparityMeasurement(
            dx=np.zeros(shape), dy=np.zeros(shape),
            dt_seconds=dt, is_cross_satellite=True, weight=1.0,
        ),
        DisparityMeasurement(
            dx=np.zeros(shape), dy=np.zeros(shape),
            dt_seconds=2 * dt, is_cross_satellite=True, weight=1.0,
        ),
    ]


def _obs_to_measurements(
    obs: np.ndarray,
    dt: float,
) -> list[DisparityMeasurement]:
    """Convert an observation vector back to a list of measurements.

    Assumes the standard 4-measurement layout: 2 same-sat + 2 cross-sat,
    with dt and 2*dt.
    """
    n_meas = obs.shape[-1] // 2
    measurements = []
    for k in range(n_meas):
        is_cross = k >= 2
        meas_dt = dt if (k % 2 == 0) else 2 * dt
        measurements.append(DisparityMeasurement(
            dx=obs[..., 2 * k],
            dy=obs[..., 2 * k + 1],
            dt_seconds=meas_dt,
            is_cross_satellite=is_cross,
            weight=1.0,
        ))
    return measurements
