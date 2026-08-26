"""Geostationary projection math per GOES-R PUG Vol 3 Section 4.2.8.

Provides forward and inverse projection between fixed-grid scan angles
and geodetic latitude/longitude, plus viewing geometry and parallax
displacement computations.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from planetary_imaging.satellites.constants import (
    WGS84,
    GeoSatellite,
    WGS84_DEFAULT,
)


def scan_angles_to_latlon(
    x: npt.NDArray[np.floating[npt.NBitBase]],
    y: npt.NDArray[np.floating[npt.NBitBase]],
    satellite: GeoSatellite,
    ellipsoid: WGS84 = WGS84_DEFAULT,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert fixed-grid scan angles to geodetic latitude and longitude.

    Implements the forward projection from GOES-R PUG Vol 3 Section 4.2.8.
    Off-disk pixels (where the discriminant is negative) are set to NaN.

    Args:
        x: Scan angle in the E/W direction in radians.
        y: Scan angle in the N/S direction in radians.
        satellite: Geostationary satellite configuration.
        ellipsoid: WGS84 ellipsoid parameters.

    Returns:
        Tuple of (lat_deg, lon_deg) arrays in degrees. Off-disk pixels are NaN.
    """
    r_eq = ellipsoid.semi_major_m
    r_pol = ellipsoid.semi_minor_m
    h_sat = satellite.perspective_point_height_m
    lon_0 = np.radians(satellite.subpoint_lon_deg)
    big_h = r_eq + h_sat

    cos_x = np.cos(x)
    sin_x = np.sin(x)
    cos_y = np.cos(y)
    sin_y = np.sin(y)

    a = sin_x**2 + cos_x**2 * (cos_y**2 + (r_eq / r_pol) ** 2 * sin_y**2)
    b = -2.0 * big_h * cos_x * cos_y
    c = big_h**2 - r_eq**2

    discriminant = b**2 - 4.0 * a * c

    # Off-disk mask
    valid = discriminant >= 0.0
    disc_safe = np.where(valid, discriminant, 0.0)

    r_s = (-b - np.sqrt(disc_safe)) / (2.0 * a)

    s_x = r_s * cos_x * cos_y
    s_y = -r_s * sin_x
    s_z = r_s * cos_x * sin_y

    lat_rad = np.arctan(
        (r_eq / r_pol) ** 2 * s_z / np.sqrt((big_h - s_x) ** 2 + s_y**2)
    )
    lon_rad = lon_0 - np.arctan2(s_y, big_h - s_x)

    lat_deg = np.where(valid, np.degrees(lat_rad), np.nan)
    lon_deg = np.where(valid, np.degrees(lon_rad), np.nan)

    return lat_deg, lon_deg


def latlon_to_scan_angles(
    lat_deg: npt.NDArray[np.floating[npt.NBitBase]],
    lon_deg: npt.NDArray[np.floating[npt.NBitBase]],
    satellite: GeoSatellite,
    ellipsoid: WGS84 = WGS84_DEFAULT,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert geodetic latitude and longitude to fixed-grid scan angles.

    Implements the inverse projection from GOES-R PUG Vol 3 Section 4.2.8.

    Args:
        lat_deg: Geodetic latitude in degrees.
        lon_deg: Geodetic longitude in degrees.
        satellite: Geostationary satellite configuration.
        ellipsoid: WGS84 ellipsoid parameters.

    Returns:
        Tuple of (x_rad, y_rad) scan angles in radians.
    """
    r_eq = ellipsoid.semi_major_m
    r_pol = ellipsoid.semi_minor_m
    h_sat = satellite.perspective_point_height_m
    lon_0 = np.radians(satellite.subpoint_lon_deg)
    big_h = r_eq + h_sat

    lat_rad = np.radians(lat_deg)
    lon_rad = np.radians(lon_deg)

    e_sq = 1.0 - (r_pol / r_eq) ** 2

    phi_c = np.arctan((r_pol / r_eq) ** 2 * np.tan(lat_rad))
    r_c = r_pol / np.sqrt(1.0 - e_sq * np.cos(phi_c) ** 2)

    s_x = big_h - r_c * np.cos(phi_c) * np.cos(lon_rad - lon_0)
    s_y = -r_c * np.cos(phi_c) * np.sin(lon_rad - lon_0)
    s_z = r_c * np.sin(phi_c)

    y_rad = np.arctan2(s_z, s_x)
    x_rad = np.arcsin(-s_y / np.sqrt(s_x**2 + s_y**2 + s_z**2))

    return x_rad, y_rad


def compute_viewing_zenith_azimuth(
    lat_deg: npt.NDArray[np.floating[npt.NBitBase]],
    lon_deg: npt.NDArray[np.floating[npt.NBitBase]],
    satellite: GeoSatellite,
    ellipsoid: WGS84 = WGS84_DEFAULT,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute satellite viewing zenith and azimuth angles.

    Args:
        lat_deg: Geodetic latitude in degrees.
        lon_deg: Geodetic longitude in degrees.
        satellite: Geostationary satellite configuration.
        ellipsoid: WGS84 ellipsoid parameters.

    Returns:
        Tuple of (zenith_rad, azimuth_rad) arrays in radians.
    """
    r_eq = ellipsoid.semi_major_m
    r_pol = ellipsoid.semi_minor_m
    h_sat = satellite.perspective_point_height_m
    big_h = r_eq + h_sat

    lat_rad = np.radians(lat_deg)
    lon_rad = np.radians(lon_deg)
    lon_0 = np.radians(satellite.subpoint_lon_deg)
    delta_lon = lon_rad - lon_0

    e_sq = 1.0 - (r_pol / r_eq) ** 2
    phi_c = np.arctan((r_pol / r_eq) ** 2 * np.tan(lat_rad))
    r_c = r_pol / np.sqrt(1.0 - e_sq * np.cos(phi_c) ** 2)

    # Surface point in ECEF
    sx = r_c * np.cos(phi_c) * np.cos(delta_lon)
    sy = r_c * np.cos(phi_c) * np.sin(delta_lon)
    sz = r_c * np.sin(phi_c)

    # Vector from surface point to satellite (satellite is at (H, 0, 0))
    dx = big_h - sx
    dy = -sy
    dz = -sz

    # Distance to satellite
    dist = np.sqrt(dx**2 + dy**2 + dz**2)

    # Surface normal in geocentric frame (approximation using geodetic normal)
    nx = np.cos(lat_rad) * np.cos(delta_lon)
    ny = np.cos(lat_rad) * np.sin(delta_lon)
    nz = np.sin(lat_rad)

    # Zenith angle = angle between surface normal and satellite direction
    cos_zenith = (dx * nx + dy * ny + dz * nz) / dist
    cos_zenith = np.clip(cos_zenith, -1.0, 1.0)
    zenith_rad = np.arccos(cos_zenith)

    # Azimuth: project satellite vector into local tangent plane
    # East unit vector
    ex = -np.sin(delta_lon)
    ey = np.cos(delta_lon)
    ez = np.zeros_like(lat_rad)

    # North unit vector: n cross e (right-hand rule gives northward)
    north_x = ny * ez - nz * ey
    north_y = nz * ex - nx * ez
    north_z = nx * ey - ny * ex

    # Project satellite direction into tangent plane
    east_comp = dx * ex + dy * ey + dz * ez
    north_comp = dx * north_x + dy * north_y + dz * north_z

    azimuth_rad = np.arctan2(east_comp, north_comp)

    return zenith_rad, azimuth_rad


def parallax_displacement(
    lat_deg: npt.NDArray[np.floating[npt.NBitBase]],
    lon_deg: npt.NDArray[np.floating[npt.NBitBase]],
    height_m: npt.NDArray[np.floating[npt.NBitBase]] | float,
    satellite: GeoSatellite,
    ellipsoid: WGS84 = WGS84_DEFAULT,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute apparent scan angle shift for elevated features due to parallax.

    Features at non-zero height appear displaced from their true position
    when viewed from the satellite. This function computes the scan angle
    displacement (dx, dy) in radians.

    Args:
        lat_deg: Geodetic latitude in degrees.
        lon_deg: Geodetic longitude in degrees.
        height_m: Feature height above the ellipsoid in metres.
        satellite: Geostationary satellite configuration.
        ellipsoid: WGS84 ellipsoid parameters.

    Returns:
        Tuple of (dx_rad, dy_rad) scan angle displacements in radians.
        Zero when height_m is zero.
    """
    # Scan angles at surface level
    x_surf, y_surf = latlon_to_scan_angles(lat_deg, lon_deg, satellite, ellipsoid)

    r_eq = ellipsoid.semi_major_m
    r_pol = ellipsoid.semi_minor_m
    h_sat = satellite.perspective_point_height_m
    lon_0 = np.radians(satellite.subpoint_lon_deg)
    big_h = r_eq + h_sat

    lat_rad = np.radians(lat_deg)
    lon_rad = np.radians(lon_deg)
    delta_lon = lon_rad - lon_0

    e_sq = 1.0 - (r_pol / r_eq) ** 2
    phi_c = np.arctan((r_pol / r_eq) ** 2 * np.tan(lat_rad))
    r_c = r_pol / np.sqrt(1.0 - e_sq * np.cos(phi_c) ** 2)

    height_arr = np.asarray(height_m, dtype=np.float64)

    # Elevated point in satellite-centered coordinates (PUG convention).
    # Surface point + height along the geodetic normal, projected into
    # the satellite frame where x points from satellite toward sub-sat point.
    cos_lat = np.cos(lat_rad)
    sin_lat = np.sin(lat_rad)
    cos_dlon = np.cos(delta_lon)
    sin_dlon = np.sin(delta_lon)

    s_x_elev = big_h - (
        r_c * np.cos(phi_c) * cos_dlon + height_arr * cos_lat * cos_dlon
    )
    s_y_elev = -(
        r_c * np.cos(phi_c) * sin_dlon + height_arr * cos_lat * sin_dlon
    )
    s_z_elev = r_c * np.sin(phi_c) + height_arr * sin_lat

    # Scan angles for the elevated point per PUG formulae
    y_elev = np.arctan2(s_z_elev, s_x_elev)
    x_elev = np.arcsin(
        -s_y_elev / np.sqrt(s_x_elev**2 + s_y_elev**2 + s_z_elev**2)
    )

    dx_rad = x_elev - x_surf
    dy_rad = y_elev - y_surf

    return dx_rad, dy_rad
