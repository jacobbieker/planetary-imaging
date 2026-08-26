"""Tests for global grid definition and regridding utilities."""

from __future__ import annotations

import numpy as np
import pytest

from planetary_imaging.grid.global_grid import GlobalGridSpec
from planetary_imaging.grid.regrid import (
    apply_regrid,
    compute_great_circle_distance,
    compute_regrid_weights,
)


class TestGlobalGridSpec:
    """Tests for the GlobalGridSpec class."""

    def test_grid_dimensions(self):
        grid = GlobalGridSpec()
        assert grid.num_lat == 1621
        assert grid.num_lon == 3601

    def test_latitude_bounds(self):
        grid = GlobalGridSpec()
        lats = grid.latitude_array()
        assert lats[0] == pytest.approx(-81.0)
        assert lats[-1] == pytest.approx(81.0)

    def test_longitude_bounds(self):
        grid = GlobalGridSpec()
        lons = grid.longitude_array()
        assert lons[0] == pytest.approx(-180.0)
        assert lons[-1] == pytest.approx(180.0)

    def test_spacing_uniformity(self):
        grid = GlobalGridSpec()
        lats = grid.latitude_array()
        lons = grid.longitude_array()
        lat_diffs = np.diff(lats)
        lon_diffs = np.diff(lons)
        np.testing.assert_allclose(lat_diffs, 0.1, atol=1e-10)
        np.testing.assert_allclose(lon_diffs, 0.1, atol=1e-10)

    def test_meshgrid_shapes(self):
        grid = GlobalGridSpec()
        lat_2d, lon_2d = grid.meshgrid()
        assert lat_2d.shape == (1621, 3601)
        assert lon_2d.shape == (1621, 3601)

    def test_xarray_coords_cf(self):
        grid = GlobalGridSpec()
        ds = grid.to_xarray_coords()
        assert "latitude" in ds.coords
        assert "longitude" in ds.coords
        assert ds.coords["latitude"].attrs["units"] == "degrees_north"
        assert ds.coords["latitude"].attrs["standard_name"] == "latitude"
        assert ds.coords["longitude"].attrs["units"] == "degrees_east"
        assert ds.coords["longitude"].attrs["standard_name"] == "longitude"

    def test_coverage_mask_subsatellite(self):
        grid = GlobalGridSpec()
        mask = grid.satellite_coverage_mask(subsatellite_lon=0.0)
        lats = grid.latitude_array()
        lons = grid.longitude_array()
        lat_idx = np.argmin(np.abs(lats - 0.0))
        lon_idx = np.argmin(np.abs(lons - 0.0))
        assert mask[lat_idx, lon_idx]

    def test_coverage_mask_antipodal(self):
        grid = GlobalGridSpec()
        mask = grid.satellite_coverage_mask(subsatellite_lon=0.0)
        lons = grid.longitude_array()
        lats = grid.latitude_array()
        lat_idx = np.argmin(np.abs(lats - 0.0))
        lon_idx = np.argmin(np.abs(lons - 180.0))
        assert not mask[lat_idx, lon_idx]

    def test_coverage_mask_boundary(self):
        grid = GlobalGridSpec()
        mask = grid.satellite_coverage_mask(subsatellite_lon=0.0, fov_radius_deg=81.0)
        lats = grid.latitude_array()
        lons = grid.longitude_array()
        lat_idx = np.argmin(np.abs(lats - 0.0))
        lon_idx = np.argmin(np.abs(lons - 81.0))
        assert mask[lat_idx, lon_idx]

    def test_four_satellites_global_coverage(self):
        grid = GlobalGridSpec()
        sat_lons = [-75.2, -137.2, 0.0, 128.2]
        combined_mask = np.zeros((grid.num_lat, grid.num_lon), dtype=bool)
        for lon in sat_lons:
            combined_mask |= grid.satellite_coverage_mask(subsatellite_lon=lon)
        assert combined_mask.all()

    def test_custom_grid(self):
        grid = GlobalGridSpec(resolution_deg=1.0)
        assert grid.num_lat == 163
        assert grid.num_lon == 361


class TestGreatCircleDistance:
    """Tests for the great-circle distance function."""

    def test_great_circle_distance_zero(self):
        lats = np.array([45.0])
        lons = np.array([90.0])
        dist = compute_great_circle_distance(lats, lons, 45.0, 90.0)
        np.testing.assert_allclose(dist, 0.0, atol=1e-10)

    def test_great_circle_distance_pole(self):
        lats = np.array([0.0])
        lons = np.array([0.0])
        dist = compute_great_circle_distance(lats, lons, 90.0, 0.0)
        np.testing.assert_allclose(dist, 90.0, atol=1e-10)


class TestRegridding:
    """Tests for regridding utilities."""

    def test_identity_regrid(self):
        small_grid = GlobalGridSpec(
            resolution_deg=1.0,
            lat_min=0.0, lat_max=9.0,
            lon_min=0.0, lon_max=9.0,
        )
        src_lats = small_grid.latitude_array()
        src_lons = small_grid.longitude_array()
        src_data = np.arange(100, dtype=np.float32).reshape(10, 10)

        weights = compute_regrid_weights(src_lats, src_lons, small_grid, method="bilinear")
        result = apply_regrid(src_data, weights, (small_grid.num_lat, small_grid.num_lon))

        np.testing.assert_allclose(result, src_data, atol=1e-5)

    def test_bilinear_linear_field(self):
        src_grid = GlobalGridSpec(
            resolution_deg=1.0,
            lat_min=0.0, lat_max=10.0,
            lon_min=0.0, lon_max=10.0,
        )
        src_lats = src_grid.latitude_array()
        src_lons = src_grid.longitude_array()

        lat_2d, lon_2d = np.meshgrid(src_lats, src_lons, indexing="ij")
        src_data = (2.0 * lat_2d + 3.0 * lon_2d).astype(np.float32)

        target_grid = GlobalGridSpec(
            resolution_deg=0.5,
            lat_min=0.0, lat_max=10.0,
            lon_min=0.0, lon_max=10.0,
        )

        weights = compute_regrid_weights(src_lats, src_lons, target_grid, method="bilinear")
        result = apply_regrid(src_data, weights, (target_grid.num_lat, target_grid.num_lon))

        tgt_lat_2d, tgt_lon_2d = target_grid.meshgrid()
        expected = (2.0 * tgt_lat_2d + 3.0 * tgt_lon_2d).astype(np.float32)

        np.testing.assert_allclose(result, expected, atol=1e-4)

    def test_regrid_nan_outside_fov(self):
        src_grid = GlobalGridSpec(
            resolution_deg=1.0,
            lat_min=0.0, lat_max=5.0,
            lon_min=0.0, lon_max=5.0,
        )
        src_lats = src_grid.latitude_array()
        src_lons = src_grid.longitude_array()
        src_data = np.ones((6, 6), dtype=np.float32)

        target_grid = GlobalGridSpec(
            resolution_deg=1.0,
            lat_min=0.0, lat_max=10.0,
            lon_min=0.0, lon_max=10.0,
        )

        weights = compute_regrid_weights(src_lats, src_lons, target_grid, method="bilinear")
        result = apply_regrid(src_data, weights, (target_grid.num_lat, target_grid.num_lon))

        assert result[0, 0] == pytest.approx(1.0)
        assert np.isnan(result[10, 10])

    def test_regrid_multichannel(self):
        src_grid = GlobalGridSpec(
            resolution_deg=1.0,
            lat_min=0.0, lat_max=4.0,
            lon_min=0.0, lon_max=4.0,
        )
        src_lats = src_grid.latitude_array()
        src_lons = src_grid.longitude_array()

        num_channels = 3
        src_data = np.random.default_rng(42).random((num_channels, 5, 5)).astype(np.float32)

        weights = compute_regrid_weights(src_lats, src_lons, src_grid, method="bilinear")
        result = apply_regrid(
            src_data, weights, (src_grid.num_lat, src_grid.num_lon)
        )

        assert result.shape == (num_channels, 5, 5)
        np.testing.assert_allclose(result, src_data, atol=1e-5)
