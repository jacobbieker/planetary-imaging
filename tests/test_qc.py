"""Tests for QC modules (wind vectors and harmonized IR products)."""

from __future__ import annotations

import numpy as np
import pytest

from planetary_imaging.qc.ir_qc import (
    IRQualityFlag,
    check_brightness_temperature_range,
    check_intercalibration_consistency,
    check_limb_darkening,
    check_saturation,
    compute_ir_quality_flags,
)
from planetary_imaging.qc.wind_qc import (
    WindQualityFlag,
    apply_wind_qc,
    compute_wind_direction,
    compute_wind_speed,
    qc_height_range,
    qc_residual,
    qc_spatial_consistency,
    qc_wind_speed,
)


# ---------------------------------------------------------------------------
# Wind QC tests
# ---------------------------------------------------------------------------


class TestComputeWindSpeed:
    def test_basic_speed(self):
        u = np.array([3.0, 0.0, 4.0])
        v = np.array([4.0, 5.0, 0.0])
        speed = compute_wind_speed(u, v)
        np.testing.assert_allclose(speed, [5.0, 5.0, 4.0])

    def test_zero_wind(self):
        u = np.array([0.0])
        v = np.array([0.0])
        speed = compute_wind_speed(u, v)
        np.testing.assert_allclose(speed, [0.0])


class TestComputeWindDirection:
    def test_north_wind(self):
        u = np.array([0.0])
        v = np.array([-1.0])
        direction = compute_wind_direction(u, v)
        np.testing.assert_allclose(direction, [0.0], atol=1e-10)

    def test_east_wind(self):
        u = np.array([-1.0])
        v = np.array([0.0])
        direction = compute_wind_direction(u, v)
        np.testing.assert_allclose(direction, [90.0], atol=1e-10)

    def test_south_wind(self):
        u = np.array([0.0])
        v = np.array([1.0])
        direction = compute_wind_direction(u, v)
        np.testing.assert_allclose(direction, [180.0], atol=1e-10)

    def test_west_wind(self):
        u = np.array([1.0])
        v = np.array([0.0])
        direction = compute_wind_direction(u, v)
        np.testing.assert_allclose(direction, [270.0], atol=1e-10)


class TestQCWindSpeed:
    def test_speed_pass(self):
        u = np.array([10.0, 20.0, 30.0])
        v = np.array([10.0, 20.0, 30.0])
        result = qc_wind_speed(u, v, max_speed_ms=150.0)
        assert result.all()

    def test_speed_fail(self):
        u = np.array([100.0, 200.0])
        v = np.array([100.0, 200.0])
        result = qc_wind_speed(u, v, max_speed_ms=150.0)
        assert result[0]
        assert not result[1]


class TestQCHeightRange:
    def test_height_pass(self):
        height = np.array([0.0, 5000.0, 10000.0, 20000.0])
        result = qc_height_range(height)
        assert result.all()

    def test_height_fail(self):
        height = np.array([-1000.0, 25000.0, 5000.0])
        result = qc_height_range(height)
        assert not result[0]
        assert not result[1]
        assert result[2]


class TestQCResidual:
    def test_residual_pass(self):
        residual = np.array([1.0, 2.0, 3.0])
        result = qc_residual(residual, n_observations=8, n_states=5)
        assert result.all()

    def test_residual_fail(self):
        residual = np.array([4.0, 5.0])
        result = qc_residual(residual, n_observations=8, n_states=5)
        assert not result.any()

    def test_residual_invalid_dof(self):
        residual = np.array([1.0])
        with pytest.raises(ValueError, match="Degrees of freedom must be positive"):
            qc_residual(residual, n_observations=3, n_states=5)


class TestQCSpatialConsistency:
    def test_consistent_field(self):
        u = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        v = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        result = qc_spatial_consistency(u, v, window_size=3, max_deviation_ms=5.0)
        assert result.all()

    def test_outlier_detected(self):
        u = np.array([10.0, 10.0, 100.0, 10.0, 10.0])
        v = np.array([10.0, 10.0, 100.0, 10.0, 10.0])
        result = qc_spatial_consistency(u, v, window_size=3, max_deviation_ms=5.0)
        assert not result[2]
        assert result[0]
        assert result[-1]


class TestApplyWindQC:
    def test_clean_data(self):
        n = 10
        u = np.full(n, 5.0)
        v = np.full(n, 5.0)
        height = np.full(n, 5000.0)
        residual = np.full(n, 1.0)
        flags, valid = apply_wind_qc(u, v, height, residual, n_observations=8)
        assert valid.all()
        for f in flags:
            assert f & WindQualityFlag.GOOD

    def test_mixed_data(self):
        u = np.array([5.0, 200.0, 5.0, np.nan])
        v = np.array([5.0, 200.0, 5.0, 5.0])
        height = np.array([5000.0, 5000.0, 25000.0, 5000.0])
        residual = np.array([1.0, 1.0, 1.0, 1.0])
        flags, valid = apply_wind_qc(u, v, height, residual, n_observations=8)
        assert valid[0]
        assert flags[0] & WindQualityFlag.GOOD
        assert flags[1] & WindQualityFlag.SPEED_EXCEEDS_LIMIT
        assert not valid[1]
        assert flags[2] & WindQualityFlag.HEIGHT_OUT_OF_RANGE
        assert not valid[2]
        assert flags[3] & WindQualityFlag.MISSING_DATA
        assert not valid[3]


# ---------------------------------------------------------------------------
# IR QC tests
# ---------------------------------------------------------------------------


class TestCheckBrightnessTemperatureRange:
    def test_bt_range_pass(self):
        ir_data = np.full((5, 10), 250.0)
        result = check_brightness_temperature_range(ir_data)
        assert result.all()

    def test_bt_range_fail(self):
        ir_data = np.full((5, 10), 250.0)
        ir_data[2, 0] = 100.0
        result = check_brightness_temperature_range(ir_data)
        assert not result[2]
        assert result[0]
        assert result[1]


class TestCheckLimbDarkening:
    def test_limb_flag(self):
        angles = np.array([10.0, 50.0, 70.0, 80.0])
        result = check_limb_darkening(angles, threshold=70.0)
        assert not result[0]
        assert not result[1]
        assert result[2]
        assert result[3]


class TestCheckSaturation:
    def test_saturation_detected(self):
        ir_data = np.full((4, 10), 250.0)
        ir_data[1, 3] = 180.0
        ir_data[3, 5] = 340.0
        result = check_saturation(ir_data, sat_min=185.0, sat_max=335.0)
        assert not result[0]
        assert result[1]
        assert not result[2]
        assert result[3]

    def test_no_saturation(self):
        ir_data = np.full((3, 10), 250.0)
        result = check_saturation(ir_data, sat_min=185.0, sat_max=335.0)
        assert not result.any()


class TestCheckIntercalibrationConsistency:
    def test_consistent(self):
        preds = np.array([[250.0, 251.0, 249.5], [300.0, 300.5, 299.5]])
        result = check_intercalibration_consistency(preds, std_threshold=2.0)
        assert result.all()

    def test_inconsistent(self):
        preds = np.array([[250.0, 260.0, 240.0]])
        result = check_intercalibration_consistency(preds, std_threshold=2.0)
        assert not result[0]


class TestComputeIRQualityFlags:
    def test_clean_flags(self):
        ir_data = np.full((5, 10), 250.0)
        gap_filled = np.zeros(5, dtype=bool)
        flags = compute_ir_quality_flags(ir_data, gap_filled)
        for f in flags:
            assert f & IRQualityFlag.GOOD

    def test_gap_filled_flag(self):
        ir_data = np.full((5, 10), 250.0)
        gap_filled = np.array([False, True, False, True, False])
        flags = compute_ir_quality_flags(ir_data, gap_filled)
        assert flags[1] & IRQualityFlag.GAP_FILLED
        assert flags[3] & IRQualityFlag.GAP_FILLED
        assert not (flags[0] & IRQualityFlag.GAP_FILLED)

    def test_single_satellite_flag(self):
        ir_data = np.full((4, 10), 250.0)
        gap_filled = np.zeros(4, dtype=bool)
        num_sats = np.array([3, 1, 2, 0])
        flags = compute_ir_quality_flags(
            ir_data, gap_filled,
            num_satellites_contributing=num_sats,
        )
        assert not (flags[0] & IRQualityFlag.SINGLE_SATELLITE)
        assert flags[1] & IRQualityFlag.SINGLE_SATELLITE
        assert not (flags[2] & IRQualityFlag.SINGLE_SATELLITE)
        assert flags[3] & IRQualityFlag.SINGLE_SATELLITE

    def test_multiple_flags(self):
        ir_data = np.full((3, 10), 250.0)
        ir_data[1, 0] = 180.0
        gap_filled = np.array([False, True, False])
        angles = np.array([10.0, 80.0, 50.0])
        flags = compute_ir_quality_flags(
            ir_data, gap_filled,
            viewing_angles=angles,
            sat_min=185.0,
        )
        assert flags[0] & IRQualityFlag.GOOD
        assert flags[1] & IRQualityFlag.GAP_FILLED
        assert flags[1] & IRQualityFlag.SATURATED
        assert flags[1] & IRQualityFlag.LIMB_DARKENING
        assert not (flags[1] & IRQualityFlag.GOOD)
        assert flags[2] & IRQualityFlag.GOOD
