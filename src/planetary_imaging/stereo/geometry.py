"""Stereo parallax geometry for geostationary satellite imagery.

Implements inverse geostationary projection and Jacobian computations
for the five-state stereo wind solver per Carr et al. (2020).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

# WGS84 ellipsoid constants
R_EQ: float = 6_378_137.0  # equatorial radius [m]
R_POL: float = 6_356_752.31414  # polar radius [m]


def _latlon_to_scan_angles(
    lat_rad: float,
    lon_rad: float,
    sat_lon_rad: float,
    h_sat: float,
    r_eq: float,
    r_pol: float,
) -> tuple[float, float]:
    """Compute geostationary scan angles for a point on the ellipsoid surface.

    Args:
        lat_rad: Geodetic latitude in radians.
        lon_rad: Geodetic longitude in radians.
        sat_lon_rad: Satellite sub-point longitude in radians.
        h_sat: Distance from Earth centre to satellite [m].
        r_eq: Equatorial radius [m].
        r_pol: Polar radius [m].

    Returns:
        Tuple of (x, y) scan angles in radians.
    """
    e2 = 1.0 - (r_pol / r_eq) ** 2
    phi_c = np.arctan((r_pol / r_eq) ** 2 * np.tan(lat_rad))
    r_c = r_pol / np.sqrt(1.0 - e2 * np.cos(phi_c) ** 2)

    delta_lon = lon_rad - sat_lon_rad
    s_x = h_sat - r_c * np.cos(phi_c) * np.cos(delta_lon)
    s_y = -r_c * np.cos(phi_c) * np.sin(delta_lon)
    s_z = r_c * np.sin(phi_c)

    s_norm = np.sqrt(s_x**2 + s_y**2 + s_z**2)
    y = np.arctan(s_z / s_x)
    x = np.arcsin(-s_y / s_norm)
    return float(x), float(y)


def _latlon_height_to_scan_angles(
    lat_rad: float,
    lon_rad: float,
    height_m: float,
    sat_lon_rad: float,
    h_sat: float,
    r_eq: float,
    r_pol: float,
) -> tuple[float, float]:
    """Compute geostationary scan angles for an elevated point.

    The point is displaced along the local ellipsoid normal by ``height_m``.

    Args:
        lat_rad: Geodetic latitude in radians.
        lon_rad: Geodetic longitude in radians.
        height_m: Height above the ellipsoid [m].
        sat_lon_rad: Satellite sub-point longitude in radians.
        h_sat: Distance from Earth centre to satellite [m].
        r_eq: Equatorial radius [m].
        r_pol: Polar radius [m].

    Returns:
        Tuple of (x, y) scan angles in radians.
    """
    e2 = 1.0 - (r_pol / r_eq) ** 2

    # Radius of curvature in the prime vertical
    sin_lat = np.sin(lat_rad)
    cos_lat = np.cos(lat_rad)
    n_val = r_eq / np.sqrt(1.0 - e2 * sin_lat**2)

    # Cartesian ECEF coordinates of the elevated point
    x_ecef = (n_val + height_m) * cos_lat * np.cos(lon_rad)
    y_ecef = (n_val + height_m) * cos_lat * np.sin(lon_rad)
    z_ecef = (n_val * (1.0 - e2) + height_m) * sin_lat

    # Satellite position in ECEF (on equator at sat_lon, z=0)
    x_sat = h_sat * np.cos(sat_lon_rad)
    y_sat = h_sat * np.sin(sat_lon_rad)

    # Vector from satellite to point in ECEF
    dx = x_ecef - x_sat
    dy = y_ecef - y_sat
    dz = z_ecef

    # Rotate into satellite-centric frame (x toward Earth, y toward west, z toward north)
    cos_slon = np.cos(sat_lon_rad)
    sin_slon = np.sin(sat_lon_rad)

    s_x = -(cos_slon * dx + sin_slon * dy)  # toward satellite nadir (Earth)
    s_y = -(-sin_slon * dx + cos_slon * dy)  # East-West
    s_z = dz  # North-South

    s_norm = np.sqrt(s_x**2 + s_y**2 + s_z**2)
    y_angle = np.arctan(s_z / s_x)
    x_angle = np.arcsin(-s_y / s_norm)
    return float(x_angle), float(y_angle)


def compute_parallax_jacobian(
    lat_deg: float | npt.NDArray[np.floating],
    lon_deg: float | npt.NDArray[np.floating],
    satellite_subpoint_lon: float,
    sat_height_m: float = 35_786_023.0,
    height_m: float = 0.0,
    delta_h: float = 100.0,
) -> tuple[float | npt.NDArray[np.floating], float | npt.NDArray[np.floating]]:
    """Compute parallax Jacobian dx/dh, dy/dh via finite differences.

    Args:
        lat_deg: Geodetic latitude in degrees.
        lon_deg: Geodetic longitude in degrees.
        satellite_subpoint_lon: Satellite sub-satellite-point longitude in degrees.
        sat_height_m: Satellite altitude above Earth centre minus equatorial radius [m].
            Default is nominal GEO altitude.
        height_m: Base height above ellipsoid for evaluation [m].
        delta_h: Finite difference step [m].

    Returns:
        Tuple (dxdh, dydh) -- partial derivatives of scan angles w.r.t. height [rad/m].
    """
    h_sat = R_EQ + sat_height_m
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.deg2rad(lon_deg)
    sat_lon_rad = np.deg2rad(satellite_subpoint_lon)

    is_scalar = np.ndim(lat_deg) == 0

    lat_arr = np.atleast_1d(np.asarray(lat_rad, dtype=np.float64))
    lon_arr = np.atleast_1d(np.asarray(lon_rad, dtype=np.float64))

    dxdh = np.empty_like(lat_arr)
    dydh = np.empty_like(lat_arr)

    for i in range(lat_arr.size):
        x_plus, y_plus = _latlon_height_to_scan_angles(
            lat_arr.flat[i], lon_arr.flat[i], height_m + delta_h,
            sat_lon_rad, h_sat, R_EQ, R_POL,
        )
        x_minus, y_minus = _latlon_height_to_scan_angles(
            lat_arr.flat[i], lon_arr.flat[i], height_m - delta_h,
            sat_lon_rad, h_sat, R_EQ, R_POL,
        )
        dxdh.flat[i] = (x_plus - x_minus) / (2.0 * delta_h)
        dydh.flat[i] = (y_plus - y_minus) / (2.0 * delta_h)

    if is_scalar:
        return float(dxdh.flat[0]), float(dydh.flat[0])
    return dxdh.reshape(np.shape(lat_deg)), dydh.reshape(np.shape(lat_deg))


def compute_motion_jacobian(
    lat_deg: float | npt.NDArray[np.floating],
    lon_deg: float | npt.NDArray[np.floating],
    satellite_subpoint_lon: float,
    sat_height_m: float = 35_786_023.0,
    delta_m: float = 1000.0,
) -> tuple[
    float | npt.NDArray[np.floating],
    float | npt.NDArray[np.floating],
    float | npt.NDArray[np.floating],
    float | npt.NDArray[np.floating],
]:
    """Compute motion Jacobian (scan angle change per unit ground displacement).

    Computes partial derivatives of scan angles (x, y) with respect to
    east and north displacements at the surface.

    Args:
        lat_deg: Geodetic latitude in degrees.
        lon_deg: Geodetic longitude in degrees.
        satellite_subpoint_lon: Satellite sub-satellite-point longitude in degrees.
        sat_height_m: Satellite altitude above Earth centre minus equatorial radius [m].
        delta_m: Finite difference step in metres.

    Returns:
        Tuple (dxde, dxdn, dyde, dydn) -- partial derivatives [rad/m].
        e = east displacement, n = north displacement.
    """
    h_sat = R_EQ + sat_height_m
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.deg2rad(lon_deg)
    sat_lon_rad = np.deg2rad(satellite_subpoint_lon)

    is_scalar = np.ndim(lat_deg) == 0

    lat_arr = np.atleast_1d(np.asarray(lat_rad, dtype=np.float64))
    lon_arr = np.atleast_1d(np.asarray(lon_rad, dtype=np.float64))

    dxde = np.empty_like(lat_arr)
    dxdn = np.empty_like(lat_arr)
    dyde = np.empty_like(lat_arr)
    dydn = np.empty_like(lat_arr)

    e2 = 1.0 - (R_POL / R_EQ) ** 2

    for i in range(lat_arr.size):
        lat_i = lat_arr.flat[i]
        lon_i = lon_arr.flat[i]

        # Radius of curvature in the prime vertical
        sin_lat = np.sin(lat_i)
        n_val = R_EQ / np.sqrt(1.0 - e2 * sin_lat**2)

        # Convert delta_m east/north to delta_lon/delta_lat (radians)
        d_lon = delta_m / (n_val * np.cos(lat_i))  # east
        d_lat = delta_m / n_val  # north (approximate for meridional radius)

        # East displacement: +/- delta_m in longitude
        x_pe, y_pe = _latlon_to_scan_angles(
            lat_i, lon_i + d_lon, sat_lon_rad, h_sat, R_EQ, R_POL,
        )
        x_me, y_me = _latlon_to_scan_angles(
            lat_i, lon_i - d_lon, sat_lon_rad, h_sat, R_EQ, R_POL,
        )
        dxde.flat[i] = (x_pe - x_me) / (2.0 * delta_m)
        dyde.flat[i] = (y_pe - y_me) / (2.0 * delta_m)

        # North displacement: +/- delta_m in latitude
        x_pn, y_pn = _latlon_to_scan_angles(
            lat_i + d_lat, lon_i, sat_lon_rad, h_sat, R_EQ, R_POL,
        )
        x_mn, y_mn = _latlon_to_scan_angles(
            lat_i - d_lat, lon_i, sat_lon_rad, h_sat, R_EQ, R_POL,
        )
        dxdn.flat[i] = (x_pn - x_mn) / (2.0 * delta_m)
        dydn.flat[i] = (y_pn - y_mn) / (2.0 * delta_m)

    if is_scalar:
        return (
            float(dxde.flat[0]),
            float(dxdn.flat[0]),
            float(dyde.flat[0]),
            float(dydn.flat[0]),
        )
    shape = np.shape(lat_deg)
    return (
        dxde.reshape(shape),
        dxdn.reshape(shape),
        dyde.reshape(shape),
        dydn.reshape(shape),
    )
