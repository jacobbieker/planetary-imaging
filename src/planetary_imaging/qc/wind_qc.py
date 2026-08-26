"""Quality control routines for atmospheric wind vectors.

Provides flag-based QC checks including speed limits, height range validation,
chi-squared residual tests, and spatial consistency filtering.
"""

from __future__ import annotations

import enum

import numpy as np
import numpy.typing as npt

# Hardcoded chi-squared thresholds at the 99% confidence level for common DOF values.
# Keys are degrees of freedom, values are chi2.ppf(0.99, dof).
_CHI2_99: dict[int, float] = {
    1: 6.635,
    2: 9.210,
    3: 11.345,
    4: 13.277,
    5: 15.086,
    6: 16.812,
    7: 18.475,
    8: 20.090,
    9: 21.666,
    10: 23.209,
    15: 30.578,
    20: 37.566,
}


class WindQualityFlag(enum.IntFlag):
    """Bit-flag indicators for wind vector quality.

    Each flag represents a specific quality condition. Multiple flags can be
    combined using bitwise OR.
    """

    GOOD = 0x01
    SPEED_EXCEEDS_LIMIT = 0x02
    HEIGHT_OUT_OF_RANGE = 0x04
    HIGH_RESIDUAL = 0x08
    ILL_CONDITIONED = 0x10
    MISSING_DATA = 0x20
    SPATIAL_OUTLIER = 0x40


def compute_wind_speed(
    u: npt.NDArray[np.floating],
    v: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """Compute scalar wind speed from u and v components.

    Args:
        u: Zonal (east-west) wind component in m/s.
        v: Meridional (north-south) wind component in m/s.

    Returns:
        Wind speed in m/s, sqrt(u**2 + v**2).
    """
    return np.sqrt(u**2 + v**2)  # type: ignore[return-value]


def compute_wind_direction(
    u: npt.NDArray[np.floating],
    v: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """Compute meteorological wind direction from u and v components.

    Direction follows meteorological convention: measured in degrees clockwise
    from north, indicating where the wind is coming *from*.

    Args:
        u: Zonal (east-west) wind component in m/s.
        v: Meridional (north-south) wind component in m/s.

    Returns:
        Wind direction in degrees [0, 360).
    """
    direction = np.degrees(np.arctan2(-u, -v)) % 360
    return direction  # type: ignore[return-value]


def qc_wind_speed(
    u: npt.NDArray[np.floating],
    v: npt.NDArray[np.floating],
    max_speed_ms: float = 150.0,
) -> npt.NDArray[np.bool_]:
    """Check whether wind speed is within acceptable limits.

    Args:
        u: Zonal wind component in m/s.
        v: Meridional wind component in m/s.
        max_speed_ms: Maximum allowable wind speed in m/s.

    Returns:
        Boolean mask where True indicates the observation *passes* QC.
    """
    speed = compute_wind_speed(u, v)
    return speed <= max_speed_ms  # type: ignore[return-value]


def qc_height_range(
    height_m: npt.NDArray[np.floating],
    min_height_m: float = -500.0,
    max_height_m: float = 20000.0,
) -> npt.NDArray[np.bool_]:
    """Check whether assigned heights fall within a valid range.

    Args:
        height_m: Height assignment in metres.
        min_height_m: Minimum acceptable height in metres.
        max_height_m: Maximum acceptable height in metres.

    Returns:
        Boolean mask where True indicates the observation *passes* QC.
    """
    return (height_m >= min_height_m) & (height_m <= max_height_m)  # type: ignore[return-value]


def qc_residual(
    residual_norm: npt.NDArray[np.floating],
    n_observations: int,
    n_states: int = 5,
    confidence_level: float = 0.99,
) -> npt.NDArray[np.bool_]:
    """Chi-squared residual test for wind vector quality.

    Args:
        residual_norm: Norm of the residual vector for each observation.
        n_observations: Number of observations used in the retrieval.
        n_states: Number of state variables in the retrieval (default 5).
        confidence_level: Confidence level for the chi-squared test.

    Returns:
        Boolean mask where True indicates the observation *passes* QC.

    Raises:
        ValueError: If degrees of freedom is not positive or threshold is
            unavailable for the requested DOF.
    """
    dof = n_observations - n_states
    if dof <= 0:
        msg = f"Degrees of freedom must be positive, got {dof} (nobs={n_observations}, nstates={n_states})"
        raise ValueError(msg)

    # Use hardcoded table when possible, fall back to scipy for non-standard cases
    threshold: float | None = None
    if confidence_level == 0.99 and dof in _CHI2_99:
        threshold = _CHI2_99[dof]
    else:
        try:
            from scipy.stats import chi2  # type: ignore[import-untyped]

            threshold = float(chi2.ppf(confidence_level, dof))
        except ImportError:
            pass

    if threshold is None:
        msg = (
            f"No chi-squared threshold available for DOF={dof} at "
            f"confidence_level={confidence_level}. "
            f"Install scipy or use DOF in {sorted(_CHI2_99.keys())}."
        )
        raise ValueError(msg)

    return (residual_norm**2) <= threshold  # type: ignore[return-value]


def qc_spatial_consistency(
    u: npt.NDArray[np.floating],
    v: npt.NDArray[np.floating],
    window_size: int = 5,
    max_deviation_ms: float = 20.0,
) -> npt.NDArray[np.bool_]:
    """Check spatial consistency of wind vectors against local median.

    Args:
        u: 2-D array of zonal wind component in m/s.
        v: 2-D array of meridional wind component in m/s.
        window_size: Size of the square median-filter window (must be odd).
        max_deviation_ms: Maximum allowable deviation from the local median
            wind speed in m/s.

    Returns:
        Boolean mask where True indicates the observation *passes* QC.
    """
    speed = compute_wind_speed(u, v)

    if speed.ndim == 1:
        pad = window_size // 2
        padded = np.pad(speed, pad, mode="edge")
        local_median = np.array(
            [np.median(padded[i : i + window_size]) for i in range(len(speed))],
        )
    elif speed.ndim == 2:
        pad = window_size // 2
        padded = np.pad(speed, pad, mode="edge")
        rows, cols = speed.shape
        local_median = np.empty_like(speed)
        for i in range(rows):
            for j in range(cols):
                window = padded[i : i + window_size, j : j + window_size]
                local_median[i, j] = np.median(window)
    else:
        msg = f"Expected 1-D or 2-D arrays, got {speed.ndim}-D"
        raise ValueError(msg)

    return np.abs(speed - local_median) <= max_deviation_ms  # type: ignore[return-value]


def apply_wind_qc(
    u: npt.NDArray[np.floating],
    v: npt.NDArray[np.floating],
    height_m: npt.NDArray[np.floating],
    residual_norm: npt.NDArray[np.floating],
    n_observations: int = 8,
    n_states: int = 5,
    max_speed_ms: float = 150.0,
    min_height_m: float = -500.0,
    max_height_m: float = 20000.0,
    confidence_level: float = 0.99,
    window_size: int = 5,
    max_deviation_ms: float = 20.0,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
    """Apply all wind QC checks and return combined quality flags.

    Args:
        u: Zonal wind component in m/s.
        v: Meridional wind component in m/s.
        height_m: Height assignment in metres.
        residual_norm: Norm of the residual vector.
        n_observations: Number of observations in the retrieval.
        n_states: Number of state variables.
        max_speed_ms: Maximum allowable wind speed in m/s.
        min_height_m: Minimum acceptable height in metres.
        max_height_m: Maximum acceptable height in metres.
        confidence_level: Confidence level for chi-squared test.
        window_size: Spatial consistency window size.
        max_deviation_ms: Maximum spatial deviation in m/s.

    Returns:
        Tuple of (quality_flags, valid_mask).
    """
    flags = np.zeros(u.shape, dtype=np.uint8)

    missing = np.isnan(u) | np.isnan(v) | np.isnan(height_m) | np.isnan(residual_norm)
    flags[missing] |= WindQualityFlag.MISSING_DATA

    speed_ok = qc_wind_speed(u, v, max_speed_ms=max_speed_ms)
    flags[~speed_ok & ~missing] |= WindQualityFlag.SPEED_EXCEEDS_LIMIT

    height_ok = qc_height_range(height_m, min_height_m=min_height_m, max_height_m=max_height_m)
    flags[~height_ok & ~missing] |= WindQualityFlag.HEIGHT_OUT_OF_RANGE

    residual_ok = qc_residual(
        residual_norm,
        n_observations=n_observations,
        n_states=n_states,
        confidence_level=confidence_level,
    )
    flags[~residual_ok & ~missing] |= WindQualityFlag.HIGH_RESIDUAL

    spatial_ok = qc_spatial_consistency(
        u, v,
        window_size=window_size,
        max_deviation_ms=max_deviation_ms,
    )
    flags[~spatial_ok & ~missing] |= WindQualityFlag.SPATIAL_OUTLIER

    valid_mask = speed_ok & height_ok & residual_ok & spatial_ok & ~missing
    flags[valid_mask] |= WindQualityFlag.GOOD

    return flags, valid_mask
