"""Tests for data loading, BT conversion, and preprocessing utilities."""

from __future__ import annotations

import datetime as dt

import numpy as np
import xarray as xr

from planetary_imaging.data.goes_abi import build_s3_path
from planetary_imaging.data.preprocessing import (
    fill_missing_data,
    normalize_for_optical_flow,
    radiance_to_brightness_temperature,
    radiance_to_reflectance,
)
from planetary_imaging.satellites.constants import (
    GOES_19,
    ABIChannel,
)


def _make_channel(number: int = 14, is_emissive: bool = True) -> ABIChannel:
    return ABIChannel(
        number=number,
        wavelength_um=11.2,
        name=f"C{number:02d}",
        is_emissive=is_emissive,
        typical_height_km=0.0,
        resolution_km=2.0,
    )


class TestBuildS3Path:
    def test_path_format(self):
        channel = _make_channel(14)
        time = dt.datetime(2024, 7, 15, 18, 30, 0, tzinfo=dt.timezone.utc)
        path = build_s3_path(GOES_19, channel, time, scan_mode="F")
        assert path.startswith("s3://noaa-goes19/")
        assert "ABI-L1b-RadF" in path
        assert "C14" in path
        assert "G19" in path
        assert "/2024/" in path
        assert "/18/" in path

    def test_day_of_year(self):
        channel = _make_channel(14)
        # Jan 1 = day 1
        time = dt.datetime(2024, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
        path = build_s3_path(GOES_19, channel, time)
        assert "/001/" in path

    def test_different_channel(self):
        channel = _make_channel(8)
        time = dt.datetime(2024, 6, 1, 12, 0, 0, tzinfo=dt.timezone.utc)
        path = build_s3_path(GOES_19, channel, time)
        assert "C08" in path


class TestRadianceToBrightnessTemperature:
    def test_with_synthetic_planck_coefficients(self):
        """Verify BT = (fk2 / ln(fk1/Rad + 1) - bc1) / bc2."""
        # Use simple synthetic coefficients for a known radiance
        fk1 = 1.0e5
        fk2 = 1.0e3
        bc1 = 0.5
        bc2 = 1.0

        rad_values = np.array([100.0, 200.0, 300.0])
        expected_bt = (fk2 / np.log(fk1 / rad_values + 1.0) - bc1) / bc2

        ds = xr.Dataset(
            {"Rad": xr.DataArray(rad_values, dims=["x"])},
        )
        ds["planck_fk1"] = xr.DataArray(fk1)
        ds["planck_fk2"] = xr.DataArray(fk2)
        ds["planck_bc1"] = xr.DataArray(bc1)
        ds["planck_bc2"] = xr.DataArray(bc2)

        bt = radiance_to_brightness_temperature(ds)
        np.testing.assert_allclose(bt.values, expected_bt, rtol=1e-10)
        assert bt.attrs["units"] == "K"

    def test_higher_radiance_higher_bt(self):
        fk1 = 2.01852e7
        fk2 = 3683.344
        bc1 = 0.433
        bc2 = 0.9994

        rad_lo = np.array([50.0])
        rad_hi = np.array([100.0])

        def make_ds(rad):
            ds = xr.Dataset({"Rad": xr.DataArray(rad, dims=["x"])})
            ds["planck_fk1"] = xr.DataArray(fk1)
            ds["planck_fk2"] = xr.DataArray(fk2)
            ds["planck_bc1"] = xr.DataArray(bc1)
            ds["planck_bc2"] = xr.DataArray(bc2)
            return ds

        bt_lo = radiance_to_brightness_temperature(make_ds(rad_lo))
        bt_hi = radiance_to_brightness_temperature(make_ds(rad_hi))
        assert bt_hi.values[0] > bt_lo.values[0]


class TestRadianceToReflectance:
    def test_basic(self):
        kappa0 = 0.001
        rad = np.array([100.0, 200.0, 500.0])
        ds = xr.Dataset({"Rad": xr.DataArray(rad, dims=["x"])})
        ds["kappa0"] = xr.DataArray(kappa0)

        refl = radiance_to_reflectance(ds)
        np.testing.assert_allclose(refl.values, kappa0 * rad, rtol=1e-10)
        assert refl.attrs["units"] == "1"


class TestNormalize:
    def test_emissive_range(self):
        data = np.array([200.0, 250.0, 300.0])
        result = normalize_for_optical_flow(data, is_emissive=True, bt_range=(180.0, 330.0))
        assert result.dtype == np.float32
        assert np.all(result >= 0.0)
        assert np.all(result <= 1.0)

    def test_emissive_clipping(self):
        data = np.array([100.0, 400.0])
        result = normalize_for_optical_flow(data, is_emissive=True, bt_range=(180.0, 330.0))
        assert result[0] == pytest.approx(0.0)
        assert result[1] == pytest.approx(1.0)

    def test_reflective_range(self):
        data = np.array([0.0, 0.5, 1.0])
        result = normalize_for_optical_flow(data, is_emissive=False)
        np.testing.assert_allclose(result, [0.0, 0.5, 1.0])

    def test_reflective_clipping(self):
        data = np.array([-0.1, 1.5])
        result = normalize_for_optical_flow(data, is_emissive=False)
        assert result[0] == pytest.approx(0.0)
        assert result[1] == pytest.approx(1.0)


class TestFillMissingData:
    def test_no_nans(self):
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        result = fill_missing_data(data)
        np.testing.assert_array_equal(result, data)

    def test_small_gap_filled(self):
        data = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        result = fill_missing_data(data, max_gap_pixels=2)
        assert not np.isnan(result[0, 1])

    def test_large_gap_uses_fill_value(self):
        data = np.full((10, 10), np.nan)
        data[0, 0] = 1.0
        result = fill_missing_data(data, fill_value=-999.0, max_gap_pixels=1)
        # Most pixels are far from any valid data, should get fill_value
        # The pixel adjacent to (0,0) may get filled via nearest-neighbour
        # but distant ones should remain fill_value
        far_pixel = result[9, 9]
        assert far_pixel == -999.0
