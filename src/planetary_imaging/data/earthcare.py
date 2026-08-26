"""EarthCARE satellite data access via ESA MAAP STAC API.

Provides search, download, and loading of EarthCARE ACM-CAP Level 2B
synergistic products used as training labels for C3DIR.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

# -- Constants ----------------------------------------------------------------

_NATIVE_SPACING_KM = 0.1
"""Native vertical spacing of ACM-CAP profiles in kilometres."""

_DEFAULT_TARGET_SPACING_KM = 0.25
"""Default coarsened vertical spacing in kilometres."""

_COARSENED_BASE_KM = -0.125
"""Base altitude (km) for the first coarsened level."""

_EARTH_RADIUS_KM = 6371.0
"""Mean Earth radius in kilometres."""

# -- Dataclasses --------------------------------------------------------------


@dataclass(frozen=True)
class EarthCAREConfig:
    """Configuration for the EarthCARE STAC catalogue connection.

    Attributes:
        stac_catalog_url: Root URL of the STAC catalogue.
        collection_id: STAC collection identifier for EarthCARE L2 data.
        default_product: Default product type to search for.
        token_url: URL to obtain an authentication token.
    """

    stac_catalog_url: str = "https://catalog.maap.eo.esa.int/catalogue/"
    collection_id: str = "EarthCAREL2Validated_MAAP"
    default_product: str = "ACM_CAP_2B"
    token_url: str = (
        "https://portal.maap.eo.esa.int/ini/services/auth/token/90dToken.php"
    )


@dataclass(frozen=True)
class EarthCAREGranule:
    """Metadata for a single EarthCARE data granule.

    Attributes:
        granule_id: Unique identifier for this granule.
        product: Product type (e.g. ``ACM_CAP_2B``).
        start_time: Acquisition start time (UTC).
        end_time: Acquisition end time (UTC).
        orbit_number: Orbit number of this granule.
        download_url: URL from which the granule can be downloaded.
        file_size_bytes: Size of the file in bytes, if known.
    """

    granule_id: str
    product: str
    start_time: datetime
    end_time: datetime
    orbit_number: int
    download_url: str
    file_size_bytes: int | None = None


# -- STAC helpers -------------------------------------------------------------


def build_stac_search_body(
    collection_id: str,
    start_date: datetime,
    end_date: datetime,
    product: str,
    max_results: int,
) -> dict[str, Any]:
    """Build the JSON body for a STAC POST search request.

    Args:
        collection_id: STAC collection to search within.
        start_date: Start of the temporal search window (inclusive).
        end_date: End of the temporal search window (inclusive).
        product: Product type to filter on.
        max_results: Maximum number of items to return.

    Returns:
        A dictionary suitable for JSON-serialising as the POST body.
    """
    start_str = start_date.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_str = end_date.strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "collections": [collection_id],
        "datetime": f"{start_str}/{end_str}",
        "limit": max_results,
        "query": {"product_type": {"eq": product}},
    }


def parse_stac_item(item_dict: dict[str, Any]) -> EarthCAREGranule:
    """Parse a single STAC feature into an ``EarthCAREGranule``.

    Args:
        item_dict: A GeoJSON Feature dict from a STAC ItemCollection.

    Returns:
        A populated ``EarthCAREGranule``.
    """
    props = item_dict.get("properties", {})
    assets = item_dict.get("assets", {})

    # Resolve download URL from the first available asset.
    download_url = ""
    file_size: int | None = None
    for asset in assets.values():
        href = asset.get("href", "")
        if href:
            download_url = href
            file_size = asset.get("file:size")
            break

    start_time = datetime.fromisoformat(
        props.get("start_datetime", props.get("datetime", ""))
    )
    end_time = datetime.fromisoformat(
        props.get("end_datetime", props.get("datetime", ""))
    )

    return EarthCAREGranule(
        granule_id=item_dict.get("id", ""),
        product=props.get("product_type", ""),
        start_time=start_time,
        end_time=end_time,
        orbit_number=int(props.get("orbit_number", 0)),
        download_url=download_url,
        file_size_bytes=int(file_size) if file_size is not None else None,
    )


# -- Client -------------------------------------------------------------------


class EarthCAREClient:
    """Client for searching and downloading EarthCARE data products.

    Args:
        config: Catalogue configuration.
        token: Optional authentication token for downloads.
    """

    def __init__(
        self,
        config: EarthCAREConfig = EarthCAREConfig(),
        token: str | None = None,
    ) -> None:
        self._config = config
        self._token = token

    def set_token(self, token: str) -> None:
        """Set the authentication token for subsequent downloads.

        Args:
            token: Bearer token string.
        """
        self._token = token

    def search(
        self,
        start_date: datetime,
        end_date: datetime,
        product: str = "ACM_CAP_2B",
        max_results: int = 100,
    ) -> list[EarthCAREGranule]:
        """Search for EarthCARE granules within a temporal window.

        Args:
            start_date: Start of the search window.
            end_date: End of the search window.
            product: Product type filter.
            max_results: Maximum number of results to return.

        Returns:
            A list of matching ``EarthCAREGranule`` objects.
        """
        body = build_stac_search_body(
            collection_id=self._config.collection_id,
            start_date=start_date,
            end_date=end_date,
            product=product,
            max_results=max_results,
        )
        url = self._config.stac_catalog_url.rstrip("/") + "/search"
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:  # noqa: S310
            result = json.loads(resp.read().decode("utf-8"))

        features: list[dict[str, Any]] = result.get("features", [])
        return [parse_stac_item(f) for f in features]

    def download(
        self,
        granule: EarthCAREGranule,
        output_dir: str | Path,
        token: str | None = None,
    ) -> Path:
        """Download a granule asset file.

        Args:
            granule: The granule to download.
            output_dir: Directory to save the file into.
            token: Optional token override; falls back to the instance token.

        Returns:
            Path to the downloaded file.

        Raises:
            ValueError: If no authentication token is available.
        """
        auth_token = token or self._token
        if auth_token is None:
            msg = "An authentication token is required for downloads."
            raise ValueError(msg)

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        filename = granule.download_url.rsplit("/", maxsplit=1)[-1]
        dest = output_path / filename

        req = urllib.request.Request(
            granule.download_url,
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        with urllib.request.urlopen(req) as resp:  # noqa: S310
            dest.write_bytes(resp.read())

        return dest


# -- Dataset loading and processing -------------------------------------------


def load_acm_cap(filepath: str | Path) -> xr.Dataset:
    """Load an ACM-CAP HDF5 / NetCDF file into an ``xarray.Dataset``.

    The returned dataset has dimensions ``(profile, level)`` and includes:

    * ice_water_content, liquid_water_content, rain_water_content
    * ice_mask, liquid_mask, rain_mask, any_hydrometeor_mask
    * ice_effective_radius, liquid_effective_radius
    * latitude, longitude, altitude

    Args:
        filepath: Path to the ACM-CAP data file.

    Returns:
        An ``xarray.Dataset`` with ``(profile, level)`` dimensions.
    """
    ds = xr.open_dataset(filepath)

    expected_vars = [
        "ice_water_content",
        "liquid_water_content",
        "rain_water_content",
        "ice_mask",
        "liquid_mask",
        "rain_mask",
        "any_hydrometeor_mask",
        "ice_effective_radius",
        "liquid_effective_radius",
        "latitude",
        "longitude",
        "altitude",
    ]

    # Rename first two dims to (profile, level) when necessary.
    rename_map: dict[str, str] = {}
    dim_names = list(ds.dims)
    if len(dim_names) >= 2:  # noqa: PLR2004
        if dim_names[0] != "profile":
            rename_map[dim_names[0]] = "profile"
        if dim_names[1] != "level":
            rename_map[dim_names[1]] = "level"
    if rename_map:
        ds = ds.rename(rename_map)

    # Keep only the variables that exist in the file.
    present = [v for v in expected_vars if v in ds]
    return ds[present]


def coarsen_vertical_resolution(
    ds: xr.Dataset,
    target_spacing_km: float = _DEFAULT_TARGET_SPACING_KM,
) -> xr.Dataset:
    """Coarsen vertical resolution by binning native 100 m levels.

    Maps native 100 m levels to 80 output levels spanning -0.125 to
    19.875 km at *target_spacing_km* spacing.

    Args:
        ds: Dataset with a ``level`` dimension at 100 m native resolution.
        target_spacing_km: Desired output vertical spacing in km.

    Returns:
        A new dataset with the coarsened ``level`` dimension.
    """
    n_native = ds.sizes["level"]
    ratio = max(1, round(target_spacing_km / _NATIVE_SPACING_KM))

    # Trim trailing levels so that the native count is divisible by *ratio*.
    usable = (n_native // ratio) * ratio
    ds_trimmed = ds.isel(level=slice(0, usable))

    coarsened = ds_trimmed.coarsen(level=ratio, boundary="trim").mean()

    # Assign new altitude coordinate.
    n_out = coarsened.sizes["level"]
    new_altitudes = np.linspace(
        _COARSENED_BASE_KM,
        _COARSENED_BASE_KM + (n_out - 1) * target_spacing_km,
        n_out,
    )
    return coarsened.assign_coords(level=new_altitudes)


def _haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in km between coordinate arrays.

    Args:
        lat1: Latitudes of the first set (degrees).
        lon1: Longitudes of the first set (degrees).
        lat2: Latitudes of the second set (degrees).
        lon2: Longitudes of the second set (degrees).

    Returns:
        Array of distances in kilometres.
    """
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    )
    return _EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(a))


def collocate_with_imager(
    acm_cap_ds: xr.Dataset,
    imager_lats: np.ndarray,
    imager_lons: np.ndarray,
    imager_time: np.ndarray,
    max_time_diff_minutes: float = 2.5,
    max_distance_km: float = 5.0,
) -> xr.Dataset:
    """Find ACM-CAP profiles collocated with imager pixels.

    For each ACM-CAP profile, checks whether any imager pixel is within
    *max_distance_km* and *max_time_diff_minutes*.  Only matching
    profiles are returned.

    Args:
        acm_cap_ds: ACM-CAP dataset with ``latitude``, ``longitude``, and
            a ``time`` coordinate or variable along the ``profile`` dimension.
        imager_lats: 1-D array of imager pixel latitudes (degrees).
        imager_lons: 1-D array of imager pixel longitudes (degrees).
        imager_time: 1-D array of imager pixel times as
            ``numpy.datetime64`` values.
        max_time_diff_minutes: Maximum allowed temporal offset (minutes).
        max_distance_km: Maximum allowed spatial distance (km).

    Returns:
        Subset of *acm_cap_ds* containing only matched profiles, with an
        added ``imager_pixel_index`` variable giving the index of the
        closest imager pixel for each profile.
    """
    profile_lats = np.asarray(acm_cap_ds["latitude"].values, dtype=np.float64)
    profile_lons = np.asarray(acm_cap_ds["longitude"].values, dtype=np.float64)

    if "time" not in acm_cap_ds:
        msg = "Dataset must contain a 'time' variable or coordinate."
        raise ValueError(msg)
    profile_times = np.asarray(acm_cap_ds["time"].values, dtype="datetime64[ns]")

    imager_time_ns = np.asarray(imager_time, dtype="datetime64[ns]")
    max_td = np.timedelta64(int(max_time_diff_minutes * 60 * 1e9), "ns")

    matched_indices: list[int] = []
    pixel_indices: list[int] = []

    for i in range(len(profile_lats)):
        # Time filter.
        time_diffs = np.abs(imager_time_ns - profile_times[i])
        time_mask = time_diffs <= max_td

        if not np.any(time_mask):
            continue

        candidate_idx = np.where(time_mask)[0]
        dists = _haversine_km(
            profile_lats[i],
            profile_lons[i],
            imager_lats[candidate_idx],
            imager_lons[candidate_idx],
        )
        within = dists <= max_distance_km
        if np.any(within):
            best = candidate_idx[within][int(np.argmin(dists[within]))]
            matched_indices.append(i)
            pixel_indices.append(int(best))

    subset = acm_cap_ds.isel(profile=matched_indices)
    subset = subset.assign(
        imager_pixel_index=("profile", pixel_indices),
    )
    return subset
