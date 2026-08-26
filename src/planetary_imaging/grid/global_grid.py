"""Global equirectangular grid definition for harmonized IR products."""

from __future__ import annotations

import dataclasses

import numpy as np
import numpy.typing as npt
import xarray as xr

GRID_RESOLUTION_DEG: float = 0.1
LAT_MIN: float = -81.0
LAT_MAX: float = 81.0
LON_MIN: float = -180.0
LON_MAX: float = 180.0


@dataclasses.dataclass(frozen=True)
class GlobalGridSpec:
    """Specification of the global equirectangular output grid.

    At 0.1 degree resolution: 1621 latitude points x 3601 longitude points.
    The grid covers latitudes from -81 to +81 degrees and longitudes from
    -180 to +180 degrees, inclusive on both ends.

    Attributes:
        resolution_deg: Grid spacing in degrees.
        lat_min: Southern boundary in degrees.
        lat_max: Northern boundary in degrees.
        lon_min: Western boundary in degrees.
        lon_max: Eastern boundary in degrees.
    """

    resolution_deg: float = GRID_RESOLUTION_DEG
    lat_min: float = LAT_MIN
    lat_max: float = LAT_MAX
    lon_min: float = LON_MIN
    lon_max: float = LON_MAX

    @property
    def num_lat(self) -> int:
        """Number of latitude grid points."""
        return int(round((self.lat_max - self.lat_min) / self.resolution_deg)) + 1

    @property
    def num_lon(self) -> int:
        """Number of longitude grid points."""
        return int(round((self.lon_max - self.lon_min) / self.resolution_deg)) + 1

    def latitude_array(self) -> npt.NDArray[np.float64]:
        """Return 1D array from lat_min to lat_max inclusive."""
        return np.linspace(self.lat_min, self.lat_max, self.num_lat)

    def longitude_array(self) -> npt.NDArray[np.float64]:
        """Return 1D array from lon_min to lon_max inclusive."""
        return np.linspace(self.lon_min, self.lon_max, self.num_lon)

    def meshgrid(
        self,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return (lat_2d, lon_2d) meshgrid arrays.

        Returns:
            Tuple of 2D arrays with shape (num_lat, num_lon). The first array
            contains latitude values and the second contains longitude values.
        """
        lat = self.latitude_array()
        lon = self.longitude_array()
        lat_2d, lon_2d = np.meshgrid(lat, lon, indexing="ij")
        return lat_2d, lon_2d

    def to_xarray_coords(self) -> xr.Dataset:
        """Create xarray Dataset with CF-compliant coordinate variables.

        Returns:
            Dataset with latitude and longitude coordinate variables carrying
            CF-standard attributes (units, standard_name).
        """
        lat = self.latitude_array()
        lon = self.longitude_array()
        ds = xr.Dataset(
            coords={
                "latitude": (
                    "latitude",
                    lat,
                    {"units": "degrees_north", "standard_name": "latitude"},
                ),
                "longitude": (
                    "longitude",
                    lon,
                    {"units": "degrees_east", "standard_name": "longitude"},
                ),
            },
        )
        return ds

    def satellite_coverage_mask(
        self,
        subsatellite_lon: float,
        fov_radius_deg: float = 81.0,
    ) -> npt.NDArray[np.bool_]:
        """Boolean mask of grid points visible to a geostationary satellite.

        Uses great-circle angular distance from the sub-satellite point
        (0 degrees N, subsatellite_lon degrees E). Points beyond fov_radius_deg
        are marked False.

        Since the sub-satellite point is on the equator (lat=0):
            cos(d) = cos(lat) * cos(lon - subsatellite_lon)

        Args:
            subsatellite_lon: Sub-satellite longitude in degrees.
            fov_radius_deg: Maximum angular distance from sub-satellite point
                in degrees. Defaults to 81.0.

        Returns:
            Boolean array of shape (num_lat, num_lon) where True indicates
            the grid point is within the satellite field of view.
        """
        lat_2d, lon_2d = self.meshgrid()
        lat_rad = np.deg2rad(lat_2d)
        dlon_rad = np.deg2rad(lon_2d - subsatellite_lon)
        cos_dist = np.cos(lat_rad) * np.cos(dlon_rad)

        cos_fov = np.cos(np.deg2rad(fov_radius_deg))
        return cos_dist >= cos_fov  # type: ignore[return-value]
