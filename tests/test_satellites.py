"""Tests for satellite constants and coordinate transforms."""

from __future__ import annotations

import numpy as np
import pytest

from planetary_imaging.satellites.constants import (
    ABI_IR_CHANNELS,
    GOES_18,
    GOES_19,
    GK2A,
    METEOSAT_12,
    SATELLITE_REGISTRY,
    STEREO_WIND_CHANNELS,
    WGS84_DEFAULT,
    ABIChannel,
    GeoSatellite,
    SatelliteId,
    WGS84,
)
from planetary_imaging.satellites.coordinates import (
    compute_viewing_zenith_azimuth,
    latlon_to_scan_angles,
    parallax_displacement,
    scan_angles_to_latlon,
)


class TestWGS84:
    def test_frozen(self):
        with pytest.raises(AttributeError):
            WGS84_DEFAULT.semi_major_m = 0.0  # type: ignore[misc]

    def test_default_values(self):
        ellipsoid = WGS84()
        assert ellipsoid.semi_major_m == 6_378_137.0
        assert ellipsoid.semi_minor_m == 6_356_752.31414
        assert ellipsoid.flattening_inv == 298.2572221


class TestABIChannel:
    def test_frozen(self):
        ch = ABIChannel(
            number=14,
            wavelength_um=11.2,
            name="C14",
            is_emissive=True,
            typical_height_km=0.0,
            resolution_km=2.0,
        )
        with pytest.raises(AttributeError):
            ch.number = 99  # type: ignore[misc]

    def test_stereo_wind_channels(self):
        assert len(STEREO_WIND_CHANNELS) == 6
        numbers = [ch.number for ch in STEREO_WIND_CHANNELS]
        assert 14 in numbers
        assert 12 in numbers
        assert 10 in numbers
        assert 9 in numbers
        assert 8 in numbers
        assert 4 in numbers

    def test_stereo_channels_emissive_except_c04(self):
        for ch in STEREO_WIND_CHANNELS:
            if ch.number == 4:
                assert not ch.is_emissive
            else:
                assert ch.is_emissive

    def test_stereo_channels_3km_resolution(self):
        for ch in STEREO_WIND_CHANNELS:
            assert ch.resolution_km == 3.0

    def test_abi_ir_channels(self):
        assert len(ABI_IR_CHANNELS) == 10
        numbers = [ch.number for ch in ABI_IR_CHANNELS]
        assert numbers == list(range(7, 17))
        for ch in ABI_IR_CHANNELS:
            assert ch.is_emissive


class TestGeoSatellite:
    def test_frozen(self):
        with pytest.raises(AttributeError):
            GOES_19.name = "other"  # type: ignore[misc]

    def test_goes19(self):
        assert GOES_19.subpoint_lon_deg == -75.2
        assert GOES_19.noaa_id == 19

    def test_goes18(self):
        assert GOES_18.subpoint_lon_deg == -137.2
        assert GOES_18.noaa_id == 18

    def test_meteosat(self):
        assert METEOSAT_12.subpoint_lon_deg == 0.0

    def test_gk2a(self):
        assert GK2A.subpoint_lon_deg == 128.2

    def test_default_height(self):
        assert GOES_19.perspective_point_height_m == 35_786_023.0

    def test_satellite_registry(self):
        assert len(SATELLITE_REGISTRY) == 4
        assert SATELLITE_REGISTRY[SatelliteId.GOES_19] is GOES_19


class TestScanAnglesToLatLon:
    def test_sub_satellite_point_goes19(self):
        """Scan angles (0, 0) should map to the sub-satellite point."""
        x = np.array([0.0])
        y = np.array([0.0])
        lat, lon = scan_angles_to_latlon(x, y, GOES_19)
        assert abs(lat[0]) < 0.01
        assert abs(lon[0] - GOES_19.subpoint_lon_deg) < 0.01

    def test_sub_satellite_point_goes18(self):
        x = np.array([0.0])
        y = np.array([0.0])
        lat, lon = scan_angles_to_latlon(x, y, GOES_18)
        assert abs(lat[0]) < 0.01
        assert abs(lon[0] - GOES_18.subpoint_lon_deg) < 0.01

    def test_off_disk_nan(self):
        """Large scan angles should be off-disk and return NaN."""
        x = np.array([1.0])
        y = np.array([1.0])
        lat, lon = scan_angles_to_latlon(x, y, GOES_19)
        assert np.isnan(lat[0])
        assert np.isnan(lon[0])

    def test_vectorized(self):
        x = np.array([0.0, 0.01, 1.0])
        y = np.array([0.0, 0.01, 1.0])
        lat, lon = scan_angles_to_latlon(x, y, GOES_19)
        assert lat.shape == (3,)
        assert lon.shape == (3,)
        # First two should be valid, last should be NaN
        assert not np.isnan(lat[0])
        assert np.isnan(lat[2])


class TestLatLonToScanAngles:
    def test_sub_satellite_point(self):
        """Sub-satellite point should map to (0, 0) scan angles."""
        lat = np.array([0.0])
        lon = np.array([GOES_19.subpoint_lon_deg])
        x, y = latlon_to_scan_angles(lat, lon, GOES_19)
        assert abs(x[0]) < 1e-10
        assert abs(y[0]) < 1e-10

    def test_round_trip(self):
        """Forward then inverse projection should recover original scan angles."""
        x_orig = np.array([0.01, -0.02, 0.03])
        y_orig = np.array([0.02, 0.01, -0.01])
        lat, lon = scan_angles_to_latlon(x_orig, y_orig, GOES_19)
        x_rt, y_rt = latlon_to_scan_angles(lat, lon, GOES_19)
        np.testing.assert_allclose(x_rt, x_orig, atol=1e-10)
        np.testing.assert_allclose(y_rt, y_orig, atol=1e-10)

    def test_round_trip_goes18(self):
        x_orig = np.array([0.005, -0.01])
        y_orig = np.array([-0.005, 0.02])
        lat, lon = scan_angles_to_latlon(x_orig, y_orig, GOES_18)
        x_rt, y_rt = latlon_to_scan_angles(lat, lon, GOES_18)
        np.testing.assert_allclose(x_rt, x_orig, atol=1e-10)
        np.testing.assert_allclose(y_rt, y_orig, atol=1e-10)


class TestViewingGeometry:
    def test_sub_satellite_zenith_zero(self):
        """Viewing zenith at sub-satellite point should be near zero."""
        lat = np.array([0.0])
        lon = np.array([GOES_19.subpoint_lon_deg])
        zenith, _ = compute_viewing_zenith_azimuth(lat, lon, GOES_19)
        assert zenith[0] < 0.01  # Less than ~0.5 degrees

    def test_zenith_increases_away_from_subsatellite(self):
        lats = np.array([0.0, 20.0, 40.0])
        lons = np.array([GOES_19.subpoint_lon_deg] * 3)
        zenith, _ = compute_viewing_zenith_azimuth(lats, lons, GOES_19)
        assert zenith[0] < zenith[1] < zenith[2]


class TestParallaxDisplacement:
    def test_zero_height_zero_displacement(self):
        """Features at surface level should have zero parallax displacement."""
        lat = np.array([30.0])
        lon = np.array([-80.0])
        dx, dy = parallax_displacement(lat, lon, 0.0, GOES_19)
        np.testing.assert_allclose(dx, 0.0, atol=1e-15)
        np.testing.assert_allclose(dy, 0.0, atol=1e-15)

    def test_positive_height_nonzero_displacement(self):
        """Features above the surface should have nonzero parallax."""
        lat = np.array([30.0])
        lon = np.array([-80.0])
        dx, dy = parallax_displacement(lat, lon, 10000.0, GOES_19)
        assert not np.isclose(dx[0], 0.0) or not np.isclose(dy[0], 0.0)

    def test_displacement_increases_with_height(self):
        dx_lo, dy_lo = parallax_displacement(
            np.array([30.0]), np.array([-80.0]), 5000.0, GOES_19
        )
        dx_hi, dy_hi = parallax_displacement(
            np.array([30.0]), np.array([-80.0]), 15000.0, GOES_19
        )
        disp_lo = np.sqrt(dx_lo**2 + dy_lo**2)
        disp_hi = np.sqrt(dx_hi**2 + dy_hi**2)
        assert disp_hi[0] > disp_lo[0]
