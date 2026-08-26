"""Quality control routines for harmonized infrared (IR) products.

Provides flag-based QC checks for brightness temperatures, limb darkening,
saturation, and inter-calibration consistency across satellites.
"""

from __future__ import annotations

import enum

import numpy as np
import numpy.typing as npt

# Acceptable brightness-temperature ranges (K) for 10 standard IR channels.
# Each tuple is (min_BT, max_BT).
BT_RANGE_MIN: tuple[float, ...] = (
    180.0,  # Channel 1  (IR 3.9 um)
    180.0,  # Channel 2  (WV 6.2 um)
    180.0,  # Channel 3  (WV 6.7 um)
    180.0,  # Channel 4  (WV 7.3 um)
    180.0,  # Channel 5  (IR 8.7 um)
    180.0,  # Channel 6  (IR 9.7 um)
    180.0,  # Channel 7  (IR 10.4 um)
    180.0,  # Channel 8  (IR 10.8 um)
    180.0,  # Channel 9  (IR 12.0 um)
    180.0,  # Channel 10 (IR 13.3 um)
)

BT_RANGE_MAX: tuple[float, ...] = (
    340.0,  # Channel 1
    280.0,  # Channel 2
    280.0,  # Channel 3
    280.0,  # Channel 4
    340.0,  # Channel 5
    300.0,  # Channel 6
    340.0,  # Channel 7
    340.0,  # Channel 8
    340.0,  # Channel 9
    300.0,  # Channel 10
)


class IRQualityFlag(enum.IntFlag):
    """Bit-flag indicators for harmonized IR product quality.

    Each flag represents a specific quality condition. Multiple flags can be
    combined using bitwise OR.
    """

    GOOD = 0x01
    LIMB_DARKENING = 0x02
    SATURATED = 0x04
    GAP_FILLED = 0x08
    SINGLE_SATELLITE = 0x10
    INTERCAL_UNCERTAIN = 0x20


def check_brightness_temperature_range(
    ir_data: npt.NDArray[np.floating],
) -> npt.NDArray[np.bool_]:
    """Check that brightness temperatures are within valid ranges for all channels.

    Args:
        ir_data: Array with the last dimension representing channels (size 10).

    Returns:
        Boolean mask over the spatial dimensions where True indicates *all*
        channels are within their valid ranges.
    """
    n_channels = ir_data.shape[-1]
    in_range = np.ones(ir_data.shape[:-1], dtype=bool)
    for ch in range(min(n_channels, len(BT_RANGE_MIN))):
        ch_data = ir_data[..., ch]
        in_range &= (ch_data >= BT_RANGE_MIN[ch]) & (ch_data <= BT_RANGE_MAX[ch])
    return in_range


def check_limb_darkening(
    viewing_angles_deg: npt.NDArray[np.floating],
    threshold: float = 70.0,
) -> npt.NDArray[np.bool_]:
    """Flag pixels affected by limb darkening based on viewing angle.

    Args:
        viewing_angles_deg: Satellite viewing angle in degrees from nadir.
        threshold: Viewing angle above which limb-darkening effects are
            considered significant.

    Returns:
        Boolean mask where True indicates the pixel is *affected* by limb
        darkening (i.e., should be flagged).
    """
    return np.abs(viewing_angles_deg) >= threshold  # type: ignore[return-value]


def check_saturation(
    ir_data: npt.NDArray[np.floating],
    sat_min: float = 185.0,
    sat_max: float = 335.0,
) -> npt.NDArray[np.bool_]:
    """Detect saturated pixels in IR data.

    Args:
        ir_data: Array with the last dimension representing channels.
        sat_min: Minimum BT below which a channel is considered saturated low.
        sat_max: Maximum BT above which a channel is considered saturated high.

    Returns:
        Boolean mask over spatial dimensions where True indicates saturation.
    """
    saturated_low = np.any(ir_data <= sat_min, axis=-1)
    saturated_high = np.any(ir_data >= sat_max, axis=-1)
    return saturated_low | saturated_high  # type: ignore[return-value]


def check_intercalibration_consistency(
    per_satellite_preds: npt.NDArray[np.floating],
    std_threshold: float = 2.0,
) -> npt.NDArray[np.bool_]:
    """Check consistency of predictions across satellites.

    Args:
        per_satellite_preds: Array of shape (..., n_satellites).
        std_threshold: Maximum acceptable standard deviation across satellites.

    Returns:
        Boolean mask where True indicates the pixel *passes* the consistency check.
    """
    std = np.std(per_satellite_preds, axis=-1)
    return std <= std_threshold  # type: ignore[return-value]


def compute_ir_quality_flags(
    harmonized_ir: npt.NDArray[np.floating],
    gap_filled_mask: npt.NDArray[np.bool_],
    viewing_angles: npt.NDArray[np.floating] | None = None,
    per_satellite_preds: npt.NDArray[np.floating] | None = None,
    num_satellites_contributing: npt.NDArray[np.integer] | None = None,
    limb_threshold: float = 70.0,
    sat_min: float = 185.0,
    sat_max: float = 335.0,
    std_threshold: float = 2.0,
) -> npt.NDArray[np.uint8]:
    """Compute combined IR quality flags for harmonized products.

    Args:
        harmonized_ir: Harmonized IR brightness temperatures with the last
            dimension representing channels.
        gap_filled_mask: Boolean mask where True indicates the pixel was
            gap-filled.
        viewing_angles: Satellite viewing angles in degrees (optional).
        per_satellite_preds: Per-satellite predictions (optional).
        num_satellites_contributing: Number of satellites contributing to each
            pixel (optional).
        limb_threshold: Viewing angle threshold for limb-darkening flag.
        sat_min: Saturation floor.
        sat_max: Saturation ceiling.
        std_threshold: Inter-calibration consistency threshold.

    Returns:
        uint8 array of combined :class:`IRQualityFlag` values.
    """
    spatial_shape = harmonized_ir.shape[:-1]
    flags = np.zeros(spatial_shape, dtype=np.uint8)

    # Gap-filled flag
    flags[gap_filled_mask] |= IRQualityFlag.GAP_FILLED

    # Limb darkening
    if viewing_angles is not None:
        limb_affected = check_limb_darkening(viewing_angles, threshold=limb_threshold)
        flags[limb_affected] |= IRQualityFlag.LIMB_DARKENING

    # Saturation
    saturated = check_saturation(harmonized_ir, sat_min=sat_min, sat_max=sat_max)
    flags[saturated] |= IRQualityFlag.SATURATED

    # Inter-calibration consistency
    if per_satellite_preds is not None:
        consistent = check_intercalibration_consistency(
            per_satellite_preds,
            std_threshold=std_threshold,
        )
        flags[~consistent] |= IRQualityFlag.INTERCAL_UNCERTAIN

    # Single satellite
    if num_satellites_contributing is not None:
        single = num_satellites_contributing <= 1
        flags[single] |= IRQualityFlag.SINGLE_SATELLITE

    # Mark clean pixels as GOOD
    clean = flags == 0
    flags[clean] |= IRQualityFlag.GOOD

    return flags
