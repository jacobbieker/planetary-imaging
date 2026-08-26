"""Five-state weighted least-squares stereo wind solver.

Implements the geometric stereo wind retrieval decomposing pixel displacements
into cloud-top height, wind components, and pointing offsets per Carr et al. (2020).

State vector: [h, u, v, dx_off, dy_off]
    h      — cloud-top height [m]
    u      — eastward wind component [m/s]
    v      — northward wind component [m/s]
    dx_off — cross-satellite x pointing offset [rad]
    dy_off — cross-satellite y pointing offset [rad]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from planetary_imaging.stereo.geometry import (
    compute_motion_jacobian,
    compute_parallax_jacobian,
)


@dataclass(frozen=True)
class DisparityMeasurement:
    """A single disparity measurement between two images.

    Attributes:
        dx: Eastward scan-angle displacement array [rad], shape (H, W).
        dy: Northward scan-angle displacement array [rad], shape (H, W).
        dt_seconds: Time separation between the two images [s].
        is_cross_satellite: Whether this is a cross-satellite measurement
            (True) or a same-satellite temporal measurement (False).
        weight: Relative weight for this measurement in the WLS fit.
    """

    dx: npt.NDArray[np.floating]
    dy: npt.NDArray[np.floating]
    dt_seconds: float
    is_cross_satellite: bool
    weight: float = 1.0


@dataclass(frozen=True)
class StereoWindResult:
    """Result of the five-state stereo wind solve.

    Attributes:
        height_m: Retrieved cloud-top height [m], shape (H, W).
        u_ms: Eastward wind component [m/s], shape (H, W).
        v_ms: Northward wind component [m/s], shape (H, W).
        offsets: Pointing offsets (dx_off, dy_off) [rad], each shape (H, W).
        uncertainties: Diagonal of covariance for each state, shape (H, W, 5).
        residual_norm: Weighted residual norm per pixel, shape (H, W).
        valid_mask: Boolean mask of valid retrievals, shape (H, W).
        lat: Latitude array [deg], shape (H, W).
        lon: Longitude array [deg], shape (H, W).
    """

    height_m: npt.NDArray[np.floating]
    u_ms: npt.NDArray[np.floating]
    v_ms: npt.NDArray[np.floating]
    offsets: tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]
    uncertainties: npt.NDArray[np.floating]
    residual_norm: npt.NDArray[np.floating]
    valid_mask: npt.NDArray[np.bool_]
    lat: npt.NDArray[np.floating]
    lon: npt.NDArray[np.floating]


def build_design_matrix(
    lat_deg: npt.NDArray[np.floating],
    lon_deg: npt.NDArray[np.floating],
    measurements: list[DisparityMeasurement],
    sat_lon_a: float,
    sat_lon_b: float,
    sat_height_m: float = 35_786_023.0,
) -> npt.NDArray[np.floating]:
    """Build the design matrix for the five-state WLS solver.

    For each pixel and each measurement, two rows are generated (x and y
    scan-angle equations).

    State vector: [h, u, v, dx_off, dy_off]

    Same-satellite measurements contribute motion terms but no parallax
    or offset terms.  Cross-satellite measurements contribute parallax
    (difference between the two satellites), motion, and offset terms.

    Args:
        lat_deg: Latitude array [deg], shape (H, W).
        lon_deg: Longitude array [deg], shape (H, W).
        measurements: List of N disparity measurements.
        sat_lon_a: Sub-satellite longitude of primary satellite [deg].
        sat_lon_b: Sub-satellite longitude of secondary satellite [deg].
        sat_height_m: Satellite altitude above equatorial radius [m].

    Returns:
        Design matrix of shape (H, W, 2*N, 5).
    """
    h, w = lat_deg.shape
    n = len(measurements)
    design = np.zeros((h, w, 2 * n, 5), dtype=np.float64)

    # Precompute Jacobians for both satellites
    dxdh_a, dydh_a = compute_parallax_jacobian(
        lat_deg, lon_deg, sat_lon_a, sat_height_m=sat_height_m,
    )
    dxdh_b, dydh_b = compute_parallax_jacobian(
        lat_deg, lon_deg, sat_lon_b, sat_height_m=sat_height_m,
    )

    dxde_a, dxdn_a, dyde_a, dydn_a = compute_motion_jacobian(
        lat_deg, lon_deg, sat_lon_a, sat_height_m=sat_height_m,
    )
    dxde_b, dxdn_b, dyde_b, dydn_b = compute_motion_jacobian(
        lat_deg, lon_deg, sat_lon_b, sat_height_m=sat_height_m,
    )

    for k, meas in enumerate(measurements):
        row_x = 2 * k
        row_y = 2 * k + 1
        dt = meas.dt_seconds

        if meas.is_cross_satellite:
            # Parallax: difference of parallax Jacobians (sat_a - sat_b)
            design[:, :, row_x, 0] = dxdh_a - dxdh_b  # dh -> dx
            design[:, :, row_y, 0] = dydh_a - dydh_b  # dh -> dy

            # Motion: average of the two satellites' motion Jacobians * dt
            design[:, :, row_x, 1] = 0.5 * (dxde_a + dxde_b) * dt  # u -> dx
            design[:, :, row_x, 2] = 0.5 * (dxdn_a + dxdn_b) * dt  # v -> dx
            design[:, :, row_y, 1] = 0.5 * (dyde_a + dyde_b) * dt  # u -> dy
            design[:, :, row_y, 2] = 0.5 * (dydn_a + dydn_b) * dt  # v -> dy

            # Pointing offsets
            design[:, :, row_x, 3] = 1.0  # dx_off
            design[:, :, row_y, 4] = 1.0  # dy_off
        else:
            # Same-satellite: no parallax, no offset
            # Motion Jacobian for primary satellite * dt
            design[:, :, row_x, 1] = dxde_a * dt  # u -> dx
            design[:, :, row_x, 2] = dxdn_a * dt  # v -> dx
            design[:, :, row_y, 1] = dyde_a * dt  # u -> dy
            design[:, :, row_y, 2] = dydn_a * dt  # v -> dy

    return design


def build_observation_vector(
    measurements: list[DisparityMeasurement],
) -> npt.NDArray[np.floating]:
    """Stack disparity measurements into an observation vector.

    Args:
        measurements: List of N disparity measurements.

    Returns:
        Observation vector of shape (H, W, 2*N).
    """
    n = len(measurements)
    h, w = measurements[0].dx.shape
    obs = np.zeros((h, w, 2 * n), dtype=np.float64)

    for k, meas in enumerate(measurements):
        obs[:, :, 2 * k] = meas.dx
        obs[:, :, 2 * k + 1] = meas.dy

    return obs


def build_weight_matrix(
    measurements: list[DisparityMeasurement],
) -> npt.NDArray[np.floating]:
    """Build diagonal weight vector for WLS.

    Args:
        measurements: List of N disparity measurements.

    Returns:
        Weight vector of shape (H, W, 2*N).  Each entry is the weight
        applied to the corresponding observation.
    """
    n = len(measurements)
    h, w = measurements[0].dx.shape
    weights = np.zeros((h, w, 2 * n), dtype=np.float64)

    for k, meas in enumerate(measurements):
        weights[:, :, 2 * k] = meas.weight
        weights[:, :, 2 * k + 1] = meas.weight

    return weights


def solve_wls_pixelwise(
    design: npt.NDArray[np.floating],
    obs: npt.NDArray[np.floating],
    weights: npt.NDArray[np.floating],
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
]:
    """Solve the weighted least-squares problem pixel-by-pixel.

    Solves (H^T W H) x = H^T W y for each pixel.

    Args:
        design: Design matrix, shape (H, W, 2*N, 5).
        obs: Observation vector, shape (H, W, 2*N).
        weights: Diagonal weight vector, shape (H, W, 2*N).

    Returns:
        Tuple of:
            x_hat: State estimates, shape (H, W, 5).
            cov_diag: Diagonal of covariance matrix, shape (H, W, 5).
            residual: Weighted residual norm, shape (H, W).
    """
    # H^T W H via einsum: weight is diagonal, so W*H is just weights[:,:,:,None]*H
    hw = design * weights[..., np.newaxis]  # (H, W, 2N, 5) -- W @ H
    htwh = np.einsum("...ki,...kj->...ij", design, hw)  # (H, W, 5, 5)
    htwy = np.einsum("...ki,...k->...i", design, weights * obs)  # (H, W, 5)

    # Solve the normal equations
    x_hat = np.linalg.solve(htwh, htwy)  # (H, W, 5)

    # Covariance diagonal: diag of (H^T W H)^{-1}
    htwh_inv = np.linalg.inv(htwh)  # (H, W, 5, 5)
    cov_diag = np.diagonal(htwh_inv, axis1=-2, axis2=-1)  # (H, W, 5)

    # Weighted residual norm
    predicted = np.einsum("...ki,...i->...k", design, x_hat)  # (H, W, 2N)
    residual_vec = obs - predicted
    residual = np.sqrt(np.sum(weights * residual_vec**2, axis=-1))  # (H, W)

    return x_hat, cov_diag, residual


def solve_stereo_wind(
    lat_deg: npt.NDArray[np.floating],
    lon_deg: npt.NDArray[np.floating],
    measurements: list[DisparityMeasurement],
    sat_lon_a: float,
    sat_lon_b: float,
    sat_height_m: float = 35_786_023.0,
    chi2_threshold: float = 10.0,
    height_bounds: tuple[float, float] = (-500.0, 25_000.0),
    wind_speed_max: float = 150.0,
) -> StereoWindResult:
    """Run the full five-state stereo wind retrieval.

    Builds the design matrix, solves the WLS problem, and applies
    chi-squared quality control and physical-bounds checks.

    Args:
        lat_deg: Latitude array [deg], shape (H, W).
        lon_deg: Longitude array [deg], shape (H, W).
        measurements: List of disparity measurements (at least 3 needed
            for a 5-state solve).
        sat_lon_a: Sub-satellite longitude of primary satellite [deg].
        sat_lon_b: Sub-satellite longitude of secondary satellite [deg].
        sat_height_m: Satellite altitude above equatorial radius [m].
        chi2_threshold: Chi-squared threshold for outlier rejection.
        height_bounds: Acceptable range for retrieved height [m].
        wind_speed_max: Maximum acceptable wind speed [m/s].

    Returns:
        StereoWindResult with retrieved fields and quality masks.
    """
    design = build_design_matrix(
        lat_deg, lon_deg, measurements, sat_lon_a, sat_lon_b,
        sat_height_m=sat_height_m,
    )
    obs = build_observation_vector(measurements)
    weights = build_weight_matrix(measurements)

    x_hat, cov_diag, residual = solve_wls_pixelwise(design, obs, weights)

    height_m = x_hat[..., 0]
    u_ms = x_hat[..., 1]
    v_ms = x_hat[..., 2]
    dx_off = x_hat[..., 3]
    dy_off = x_hat[..., 4]

    # Degrees of freedom: 2*N observations - 5 states
    n_obs = 2 * len(measurements)
    dof = max(n_obs - 5, 1)
    chi2 = residual**2 / dof

    # Quality control
    valid = np.ones(lat_deg.shape, dtype=bool)
    valid &= chi2 < chi2_threshold
    valid &= height_m >= height_bounds[0]
    valid &= height_m <= height_bounds[1]
    wind_speed = np.sqrt(u_ms**2 + v_ms**2)
    valid &= wind_speed <= wind_speed_max

    return StereoWindResult(
        height_m=height_m,
        u_ms=u_ms,
        v_ms=v_ms,
        offsets=(dx_off, dy_off),
        uncertainties=cov_diag,
        residual_norm=residual,
        valid_mask=valid,
        lat=lat_deg,
        lon=lon_deg,
    )
