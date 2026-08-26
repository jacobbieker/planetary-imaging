"""Tests for the dense motion vectors pipeline."""

from __future__ import annotations

import datetime as dt
import tempfile
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import xarray as xr

from planetary_imaging.motion_vectors.config import StereoWindConfig
from planetary_imaging.motion_vectors.pipeline import (
    results_to_dataset,
    retrieve_single_channel,
    save_to_zarr,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def default_config():
    return StereoWindConfig()


@pytest.fixture()
def center_time():
    return dt.datetime(2024, 6, 15, 18, 0, 0, tzinfo=dt.timezone.utc)


@pytest.fixture()
def mock_result():
    """Build a synthetic single-channel result dict with known values."""
    ny, nx = 64, 64
    rng = np.random.default_rng(42)
    return {
        "height": rng.uniform(500, 10000, size=(ny, nx)).astype(np.float32),
        "u_wind": rng.uniform(-20, 20, size=(ny, nx)).astype(np.float32),
        "v_wind": rng.uniform(-20, 20, size=(ny, nx)).astype(np.float32),
        "chi2": rng.uniform(0, 15, size=(ny, nx)).astype(np.float32),
        "lat": np.linspace(-60, 60, ny)[:, None] * np.ones((1, nx), dtype=np.float32),
        "lon": np.linspace(-130, -60, nx)[None, :] * np.ones((ny, 1), dtype=np.float32),
        "channel_number": 14,
    }


@pytest.fixture()
def mock_results(mock_result):
    """Two-channel result dict for dataset tests."""
    ny, nx = 64, 64
    rng = np.random.default_rng(99)
    result_8 = {
        "height": rng.uniform(2000, 12000, size=(ny, nx)).astype(np.float32),
        "u_wind": rng.uniform(-30, 30, size=(ny, nx)).astype(np.float32),
        "v_wind": rng.uniform(-30, 30, size=(ny, nx)).astype(np.float32),
        "chi2": rng.uniform(0, 20, size=(ny, nx)).astype(np.float32),
        "lat": mock_result["lat"],
        "lon": mock_result["lon"],
        "channel_number": 8,
    }
    return {14: mock_result, 8: result_8}


# ---------------------------------------------------------------------------
# 1. Config defaults
# ---------------------------------------------------------------------------

class TestStereoWindConfigDefaults:
    def test_channel_count(self, default_config):
        assert default_config.n_channels == 6

    def test_channel_numbers(self, default_config):
        assert default_config.channel_numbers == (4, 8, 9, 10, 12, 14)

    def test_primary_satellite(self, default_config):
        assert default_config.primary_satellite_name == "GOES-16"
        assert default_config.primary_satellite_longitude == -75.2

    def test_secondary_satellite(self, default_config):
        assert default_config.secondary_satellite_name == "GOES-18"
        assert default_config.secondary_satellite_longitude == -137.2

    def test_temporal(self, default_config):
        assert default_config.temporal_cadence_seconds == 600
        assert default_config.n_primary_frames == 3
        assert default_config.n_secondary_frames == 2
        assert default_config.scan_mode == "F"

    def test_raft_params(self, default_config):
        assert default_config.raft_model_variant == "large"
        assert default_config.raft_weights == "C_T_SKHT_V2"
        assert default_config.raft_tile_size == 512
        assert default_config.raft_num_iterations == 20

    def test_qc_thresholds(self, default_config):
        assert default_config.qc_chi2_threshold == pytest.approx(11.345)
        assert default_config.qc_min_height_m == pytest.approx(-500.0)
        assert default_config.qc_max_height_m == pytest.approx(20000.0)
        assert default_config.qc_max_wind_ms == pytest.approx(150.0)


# ---------------------------------------------------------------------------
# 2. Config frozen
# ---------------------------------------------------------------------------

class TestStereoWindConfigFrozen:
    def test_cannot_set_attribute(self, default_config):
        with pytest.raises(FrozenInstanceError):
            default_config.primary_satellite_name = "GOES-17"

    def test_cannot_set_threshold(self, default_config):
        with pytest.raises(FrozenInstanceError):
            default_config.qc_chi2_threshold = 99.0


# ---------------------------------------------------------------------------
# 3. results_to_dataset
# ---------------------------------------------------------------------------

class TestResultsToDataset:
    def test_returns_xr_dataset(self, mock_results, center_time):
        ds = results_to_dataset(mock_results, center_time)
        assert isinstance(ds, xr.Dataset)

    def test_expected_data_vars(self, mock_results, center_time):
        ds = results_to_dataset(mock_results, center_time)
        expected_vars = {
            "height", "u_wind", "v_wind", "wind_speed", "wind_direction",
            "chi2", "quality_flag", "latitude", "longitude",
        }
        assert set(ds.data_vars) == expected_vars

    def test_dimensions(self, mock_results, center_time):
        ds = results_to_dataset(mock_results, center_time)
        assert ds.dims == {"channel": 2, "y": 64, "x": 64}

    def test_channel_coord(self, mock_results, center_time):
        ds = results_to_dataset(mock_results, center_time)
        np.testing.assert_array_equal(ds.coords["channel"].values, [8, 14])

    def test_cf_attributes_present(self, mock_results, center_time):
        ds = results_to_dataset(mock_results, center_time)
        assert ds.attrs["Conventions"] == "CF-1.8"
        assert "units" in ds["height"].attrs
        assert ds["height"].attrs["standard_name"] == "cloud_top_altitude"
        assert ds["u_wind"].attrs["standard_name"] == "eastward_wind"
        assert ds["v_wind"].attrs["standard_name"] == "northward_wind"
        assert ds["wind_speed"].attrs["standard_name"] == "wind_speed"
        assert ds["wind_direction"].attrs["standard_name"] == "wind_from_direction"
        assert ds["latitude"].attrs["units"] == "degrees_north"
        assert ds["longitude"].attrs["units"] == "degrees_east"

    def test_wind_speed_calculation(self, mock_results, center_time):
        ds = results_to_dataset(mock_results, center_time)
        u = ds["u_wind"].values
        v = ds["v_wind"].values
        expected = np.sqrt(u**2 + v**2)
        np.testing.assert_allclose(ds["wind_speed"].values, expected, rtol=1e-5)

    def test_wind_direction_range(self, mock_results, center_time):
        ds = results_to_dataset(mock_results, center_time)
        wd = ds["wind_direction"].values
        assert np.all(wd >= 0.0)
        assert np.all(wd < 360.0)

    def test_wind_direction_calculation(self, center_time):
        """Pure eastward wind (u>0, v=0) should come FROM the west (270 deg)."""
        ny, nx = 4, 4
        result = {
            "height": np.full((ny, nx), 5000.0, dtype=np.float32),
            "u_wind": np.full((ny, nx), 10.0, dtype=np.float32),
            "v_wind": np.zeros((ny, nx), dtype=np.float32),
            "chi2": np.ones((ny, nx), dtype=np.float32),
            "lat": np.zeros((ny, nx), dtype=np.float32),
            "lon": np.zeros((ny, nx), dtype=np.float32),
            "channel_number": 14,
        }
        ds = results_to_dataset({14: result}, center_time)
        np.testing.assert_allclose(ds["wind_direction"].values, 270.0, atol=1e-4)

    def test_quality_flag_values(self, center_time):
        """Verify quality flag categories."""
        ny, nx = 4, 4
        config = StereoWindConfig()
        result = {
            "height": np.full((ny, nx), 5000.0, dtype=np.float32),
            "u_wind": np.full((ny, nx), 5.0, dtype=np.float32),
            "v_wind": np.full((ny, nx), 5.0, dtype=np.float32),
            "chi2": np.full((ny, nx), 1.0, dtype=np.float32),
            "lat": np.zeros((ny, nx), dtype=np.float32),
            "lon": np.zeros((ny, nx), dtype=np.float32),
            "channel_number": 14,
        }
        # Low chi2, valid height/wind -> good (0)
        ds = results_to_dataset({14: result}, center_time, config)
        np.testing.assert_array_equal(ds["quality_flag"].values, 0)

        # chi2 above threshold -> bad (2)
        result_bad = {**result, "chi2": np.full((ny, nx), 20.0, dtype=np.float32)}
        ds_bad = results_to_dataset({14: result_bad}, center_time, config)
        np.testing.assert_array_equal(ds_bad["quality_flag"].values, 2)


# ---------------------------------------------------------------------------
# 4. save_to_zarr round-trip
# ---------------------------------------------------------------------------

class TestSaveToZarr:
    def test_round_trip(self, mock_results, center_time):
        ds = results_to_dataset(mock_results, center_time)
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = str(Path(tmpdir) / "test.zarr")
            save_to_zarr(ds, store_path, mode="w")
            loaded = xr.open_zarr(store_path)
            xr.testing.assert_equal(ds, loaded)


# ---------------------------------------------------------------------------
# 5. retrieve_single_channel call order
# ---------------------------------------------------------------------------

class TestRetrieveSingleChannel:
    @mock.patch("planetary_imaging.motion_vectors.pipeline.data", create=True)
    @mock.patch("planetary_imaging.motion_vectors.pipeline.optical_flow", create=True)
    @mock.patch("planetary_imaging.motion_vectors.pipeline.stereo", create=True)
    def test_call_order(self, mock_stereo, mock_optical_flow, mock_data, center_time):
        """Verify that the pipeline calls modules in the correct order."""
        config = StereoWindConfig()
        ny, nx = 16, 16
        dummy_frame = np.zeros((ny, nx), dtype=np.float32)
        dummy_flow = np.zeros((ny, nx, 2), dtype=np.float32)
        dummy_scan = np.zeros((ny, nx, 2), dtype=np.float32)

        # Configure mock return values
        mock_data.load_primary_triplet.return_value = [dummy_frame] * 3
        mock_data.load_secondary_pair.return_value = [dummy_frame] * 2
        mock_data.preprocess.side_effect = lambda f: f
        mock_data.remap_to_primary.side_effect = lambda frame, **kw: frame
        mock_data.get_lat_lon.return_value = (
            np.zeros((ny, nx), dtype=np.float32),
            np.zeros((ny, nx), dtype=np.float32),
        )

        mock_optical_flow.run_raft.return_value = dummy_flow
        mock_stereo.pixel_to_scan_angle.return_value = dummy_scan
        mock_stereo.solve_wls.return_value = {
            "height": np.zeros((ny, nx), dtype=np.float32),
            "u_wind": np.zeros((ny, nx), dtype=np.float32),
            "v_wind": np.zeros((ny, nx), dtype=np.float32),
            "chi2": np.zeros((ny, nx), dtype=np.float32),
        }

        # Patch the lazy imports inside retrieve_single_channel
        with (
            mock.patch.dict(
                "sys.modules",
                {
                    "planetary_imaging.data": mock_data,
                    "planetary_imaging.optical_flow": mock_optical_flow,
                    "planetary_imaging.stereo": mock_stereo,
                },
            ),
        ):
            result = retrieve_single_channel(14, center_time, config)

        # Verify calls
        mock_data.load_primary_triplet.assert_called_once()
        mock_data.load_secondary_pair.assert_called_once()

        # preprocess called for 3 primary + 2 secondary = 5 frames
        assert mock_data.preprocess.call_count == 5

        # remap called for 2 secondary frames
        assert mock_data.remap_to_primary.call_count == 2

        # RAFT called on 4 pairs
        assert mock_optical_flow.run_raft.call_count == 4

        # pixel_to_scan_angle called on 4 flows
        assert mock_stereo.pixel_to_scan_angle.call_count == 4

        # solve_wls called once
        mock_stereo.solve_wls.assert_called_once()

        # Result dict has expected keys
        assert set(result.keys()) == {
            "height", "u_wind", "v_wind", "chi2", "lat", "lon", "channel_number",
        }
        assert result["channel_number"] == 14
