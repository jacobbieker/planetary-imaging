"""Tests for the EarthCARE data access client."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import xarray as xr

from planetary_imaging.data.earthcare import (
    EarthCAREClient,
    EarthCAREConfig,
    EarthCAREGranule,
    build_stac_search_body,
    coarsen_vertical_resolution,
    collocate_with_imager,
    load_acm_cap,
    parse_stac_item,
)

# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------

SAMPLE_STAC_ITEM = {
    "id": "EC_ACM_CAP_2B_20250601T120000",
    "type": "Feature",
    "properties": {
        "datetime": "2025-06-01T12:00:00Z",
        "start_datetime": "2025-06-01T12:00:00Z",
        "end_datetime": "2025-06-01T12:05:00Z",
        "product_type": "ACM_CAP_2B",
        "orbit_number": 1234,
    },
    "assets": {
        "data": {
            "href": "https://example.com/data/EC_ACM_CAP_2B_20250601.nc",
            "file:size": 52428800,
        }
    },
}


def _make_acm_cap_dataset(
    n_profiles=10,
    n_levels=200,
    with_time=True,
    base_time="2025-06-01T12:00:00",
):
    """Build a minimal ACM-CAP-like xarray Dataset for testing."""
    rng = np.random.default_rng(42)
    data_vars = {
        "ice_water_content": (["profile", "level"], rng.random((n_profiles, n_levels))),
        "liquid_water_content": (["profile", "level"], rng.random((n_profiles, n_levels))),
        "rain_water_content": (["profile", "level"], rng.random((n_profiles, n_levels))),
        "ice_mask": (["profile", "level"], rng.integers(0, 2, (n_profiles, n_levels))),
        "liquid_mask": (["profile", "level"], rng.integers(0, 2, (n_profiles, n_levels))),
        "rain_mask": (["profile", "level"], rng.integers(0, 2, (n_profiles, n_levels))),
        "any_hydrometeor_mask": (
            ["profile", "level"],
            rng.integers(0, 2, (n_profiles, n_levels)),
        ),
        "ice_effective_radius": (["profile", "level"], rng.random((n_profiles, n_levels))),
        "liquid_effective_radius": (["profile", "level"], rng.random((n_profiles, n_levels))),
        "latitude": (["profile"], np.linspace(50, 55, n_profiles)),
        "longitude": (["profile"], np.linspace(-1, 1, n_profiles)),
        "altitude": (["level"], np.linspace(0, 20, n_levels)),
    }
    coords = {}
    if with_time:
        base = np.datetime64(base_time)
        times = base + np.arange(n_profiles).astype("timedelta64[s]")
        coords["time"] = ("profile", times)
    return xr.Dataset(data_vars, coords=coords)


# ---------------------------------------------------------------------------
# 1. EarthCAREConfig defaults
# ---------------------------------------------------------------------------


class TestEarthCAREConfig:
    def test_default_values(self):
        cfg = EarthCAREConfig()
        assert cfg.stac_catalog_url == "https://catalog.maap.eo.esa.int/catalogue/"
        assert cfg.collection_id == "EarthCAREL2Validated_MAAP"
        assert cfg.default_product == "ACM_CAP_2B"
        assert "token" in cfg.token_url.lower() or "Token" in cfg.token_url

    def test_frozen(self):
        cfg = EarthCAREConfig()
        with pytest.raises(AttributeError):
            cfg.collection_id = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 2. build_stac_search_body
# ---------------------------------------------------------------------------


class TestBuildStacSearchBody:
    def test_correct_format(self):
        start = datetime(2025, 6, 1, tzinfo=timezone.utc)
        end = datetime(2025, 6, 30, tzinfo=timezone.utc)
        body = build_stac_search_body(
            collection_id="EarthCAREL2Validated_MAAP",
            start_date=start,
            end_date=end,
            product="ACM_CAP_2B",
            max_results=50,
        )
        assert body["collections"] == ["EarthCAREL2Validated_MAAP"]
        assert "2025-06-01" in body["datetime"]
        assert "2025-06-30" in body["datetime"]
        assert body["limit"] == 50
        assert body["query"]["product_type"]["eq"] == "ACM_CAP_2B"


# ---------------------------------------------------------------------------
# 3. parse_stac_item
# ---------------------------------------------------------------------------


class TestParseStacItem:
    def test_parses_correctly(self):
        granule = parse_stac_item(SAMPLE_STAC_ITEM)
        assert granule.granule_id == "EC_ACM_CAP_2B_20250601T120000"
        assert granule.product == "ACM_CAP_2B"
        assert granule.orbit_number == 1234
        assert granule.download_url == "https://example.com/data/EC_ACM_CAP_2B_20250601.nc"
        assert granule.file_size_bytes == 52428800
        assert granule.start_time.year == 2025
        assert granule.end_time.minute == 5


# ---------------------------------------------------------------------------
# 4. search with mock response
# ---------------------------------------------------------------------------


class TestClientSearch:
    @patch("planetary_imaging.data.earthcare.urllib.request.urlopen")
    def test_search_returns_granules(self, mock_urlopen):
        response_body = json.dumps({
            "type": "FeatureCollection",
            "features": [SAMPLE_STAC_ITEM, SAMPLE_STAC_ITEM],
        }).encode("utf-8")
        mock_resp = MagicMock()
        mock_resp.read.return_value = response_body
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_urlopen.return_value = mock_resp

        client = EarthCAREClient()
        granules = client.search(
            start_date=datetime(2025, 6, 1, tzinfo=timezone.utc),
            end_date=datetime(2025, 6, 30, tzinfo=timezone.utc),
        )
        assert len(granules) == 2
        assert all(isinstance(g, EarthCAREGranule) for g in granules)
        mock_urlopen.assert_called_once()


# ---------------------------------------------------------------------------
# 5. EarthCAREGranule frozen
# ---------------------------------------------------------------------------


class TestEarthCAREGranule:
    def test_frozen(self):
        g = parse_stac_item(SAMPLE_STAC_ITEM)
        with pytest.raises(AttributeError):
            g.granule_id = "changed"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 6. load_acm_cap with synthetic data
# ---------------------------------------------------------------------------


class TestLoadAcmCap:
    def test_load_synthetic(self, tmp_path):
        ds = _make_acm_cap_dataset(n_profiles=5, n_levels=100, with_time=False)
        fpath = tmp_path / "acm_cap_test.nc"
        ds.to_netcdf(fpath)

        loaded = load_acm_cap(fpath)
        assert "profile" in loaded.dims
        assert "level" in loaded.dims
        assert "ice_water_content" in loaded
        assert "latitude" in loaded
        assert loaded.sizes["profile"] == 5
        assert loaded.sizes["level"] == 100


# ---------------------------------------------------------------------------
# 7. coarsen_vertical_resolution
# ---------------------------------------------------------------------------


class TestCoarsenVerticalResolution:
    def test_200_to_80_levels(self):
        ds = _make_acm_cap_dataset(n_profiles=4, n_levels=200, with_time=False)
        coarsened = coarsen_vertical_resolution(ds, target_spacing_km=0.25)
        assert coarsened.sizes["level"] == 80
        assert coarsened.sizes["profile"] == 4

    def test_altitude_coordinates(self):
        ds = _make_acm_cap_dataset(n_profiles=2, n_levels=200, with_time=False)
        coarsened = coarsen_vertical_resolution(ds, target_spacing_km=0.25)
        altitudes = coarsened.coords["level"].values
        assert len(altitudes) == 80
        np.testing.assert_allclose(altitudes[0], -0.125, atol=1e-6)


# ---------------------------------------------------------------------------
# 8. collocate_with_imager – spatial matching
# ---------------------------------------------------------------------------


class TestCollocateWithImager:
    def test_nearby_points_matched(self):
        ds = _make_acm_cap_dataset(n_profiles=5, n_levels=10, with_time=True)
        # Imager pixels that are very close to the first two profiles.
        imager_lats = ds["latitude"].values[:2] + 0.001
        imager_lons = ds["longitude"].values[:2] + 0.001
        base = np.datetime64("2025-06-01T12:00:00")
        imager_time = base + np.array([0, 1], dtype="timedelta64[s]")

        result = collocate_with_imager(
            ds, imager_lats, imager_lons, imager_time, max_distance_km=5.0
        )
        assert result.sizes["profile"] >= 1

    def test_far_points_excluded(self):
        ds = _make_acm_cap_dataset(n_profiles=5, n_levels=10, with_time=True)
        # Imager pixels very far away.
        imager_lats = np.array([0.0, -30.0])
        imager_lons = np.array([100.0, 120.0])
        base = np.datetime64("2025-06-01T12:00:00")
        imager_time = base + np.array([0, 1], dtype="timedelta64[s]")

        result = collocate_with_imager(
            ds, imager_lats, imager_lons, imager_time, max_distance_km=5.0
        )
        assert result.sizes["profile"] == 0


# ---------------------------------------------------------------------------
# 9. collocate time filtering
# ---------------------------------------------------------------------------


class TestCollocateTimeFiltering:
    def test_within_time_matched(self):
        ds = _make_acm_cap_dataset(n_profiles=3, n_levels=10, with_time=True)
        imager_lats = ds["latitude"].values[:1] + 0.0001
        imager_lons = ds["longitude"].values[:1] + 0.0001
        # Within 2.5 minutes of the first profile.
        imager_time = np.array(
            [np.datetime64("2025-06-01T12:00:00")], dtype="datetime64[ns]"
        )
        result = collocate_with_imager(
            ds, imager_lats, imager_lons, imager_time, max_time_diff_minutes=2.5
        )
        assert result.sizes["profile"] >= 1

    def test_outside_time_excluded(self):
        ds = _make_acm_cap_dataset(n_profiles=3, n_levels=10, with_time=True)
        imager_lats = ds["latitude"].values[:1] + 0.0001
        imager_lons = ds["longitude"].values[:1] + 0.0001
        # 10 minutes later – outside the 2.5-minute window.
        imager_time = np.array(
            [np.datetime64("2025-06-01T12:10:00")], dtype="datetime64[ns]"
        )
        result = collocate_with_imager(
            ds, imager_lats, imager_lons, imager_time, max_time_diff_minutes=2.5
        )
        assert result.sizes["profile"] == 0
