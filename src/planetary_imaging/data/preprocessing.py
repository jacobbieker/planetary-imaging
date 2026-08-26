"""Data preprocessing utilities for ABI radiance and reflectance data.

Includes brightness temperature conversion, reflectance factor calculation,
normalization for optical flow, grid remapping, and missing data filling.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import xarray as xr

if TYPE_CHECKING:
    from planetary_imaging.satellites.constants import GeoSatellite


def radiance_to_brightness_temperature(ds: xr.Dataset) -> xr.DataArray:
    """Convert ABI radiance to brightness temperature using Planck inversion.

    Uses the calibration coefficients stored in the dataset:
    ``BT = (fk2 / ln(fk1 / Rad + 1) - bc1) / bc2``

    Args:
        ds: xarray Dataset containing 'Rad' variable and Planck calibration
            attributes (planck_fk1, planck_fk2, planck_bc1, planck_bc2).

    Returns:
        Brightness temperature DataArray in Kelvin.
    """
    rad = ds["Rad"]
    fk1 = ds["planck_fk1"].item()
    fk2 = ds["planck_fk2"].item()
    bc1 = ds["planck_bc1"].item()
    bc2 = ds["planck_bc2"].item()

    bt: xr.DataArray = (fk2 / np.log(fk1 / rad + 1.0) - bc1) / bc2
    bt.name = "brightness_temperature"
    bt.attrs["units"] = "K"
    bt.attrs["long_name"] = "Brightness Temperature"
    return bt


def radiance_to_reflectance(ds: xr.Dataset) -> xr.DataArray:
    """Convert ABI radiance to reflectance factor.

    Uses the calibration coefficient kappa0 stored in the dataset:
    ``Refl = kappa0 * Rad``

    Args:
        ds: xarray Dataset containing 'Rad' variable and reflectance
            calibration attribute (kappa0).

    Returns:
        Reflectance factor DataArray (unitless).
    """
    rad = ds["Rad"]
    kappa0 = ds["kappa0"].item()

    refl: xr.DataArray = kappa0 * rad
    refl.name = "reflectance"
    refl.attrs["units"] = "1"
    refl.attrs["long_name"] = "Reflectance Factor"
    return refl


def normalize_for_optical_flow(
    data: npt.NDArray[np.floating[npt.NBitBase]],
    is_emissive: bool,
    bt_range: tuple[float, float] = (180.0, 330.0),
) -> npt.NDArray[np.float32]:
    """Normalize data to [0, 1] range for optical flow processing.

    For emissive channels, clips to the given brightness temperature range
    and rescales. For reflective channels, clips to [0, 1] directly.

    Args:
        data: Input data array (brightness temperature for emissive, or
            reflectance for reflective channels).
        is_emissive: Whether the channel is emissive (IR) or reflective (VIS).
        bt_range: Min and max brightness temperature for clipping emissive data.

    Returns:
        Float32 array normalized to [0, 1].
    """
    result = np.asarray(data, dtype=np.float32)

    if is_emissive:
        bt_min, bt_max = bt_range
        result = np.clip(result, bt_min, bt_max)
        result = (result - bt_min) / (bt_max - bt_min)
    else:
        result = np.clip(result, 0.0, 1.0)

    return result


def remap_to_common_grid(
    source_ds: xr.Dataset,
    target_ds: xr.Dataset,
    satellite_source: GeoSatellite,
    satellite_target: GeoSatellite,
) -> xr.DataArray:
    """Remap source data onto the target dataset's fixed grid.

    Uses the coordinate transforms to project source data from one satellite's
    fixed grid to another's, enabling multi-satellite analysis.

    Args:
        source_ds: Source xarray Dataset with 'Rad' and coordinate variables.
        target_ds: Target xarray Dataset defining the output grid.
        satellite_source: Source satellite configuration.
        satellite_target: Target satellite configuration.

    Returns:
        DataArray on the target grid containing remapped source data.
    """
    from scipy.interpolate import RegularGridInterpolator

    from planetary_imaging.satellites.coordinates import (
        latlon_to_scan_angles,
        scan_angles_to_latlon,
    )

    # Get target grid scan angles
    target_x = target_ds["x"].values
    target_y = target_ds["y"].values
    target_xx, target_yy = np.meshgrid(target_x, target_y)

    # Convert target scan angles to lat/lon
    target_lat, target_lon = scan_angles_to_latlon(
        target_xx, target_yy, satellite_target
    )

    # Convert those lat/lon to source scan angles
    source_x_interp, source_y_interp = latlon_to_scan_angles(
        target_lat, target_lon, satellite_source
    )

    # Interpolate source data at those scan angles
    source_x = source_ds["x"].values
    source_y = source_ds["y"].values
    source_data = source_ds["Rad"].values

    interpolator = RegularGridInterpolator(
        (source_y, source_x),
        source_data,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )

    points = np.stack([source_y_interp.ravel(), source_x_interp.ravel()], axis=-1)
    remapped = interpolator(points).reshape(target_xx.shape)

    result = xr.DataArray(
        remapped,
        dims=["y", "x"],
        coords={"y": target_y, "x": target_x},
        name="Rad_remapped",
    )
    return result


def fill_missing_data(
    data: npt.NDArray[np.floating[npt.NBitBase]],
    fill_value: float = 0.0,
    max_gap_pixels: int = 5,
) -> npt.NDArray[np.floating[npt.NBitBase]]:
    """Fill small gaps in data using nearest-neighbour interpolation.

    Identifies NaN regions, dilates the valid-data mask by ``max_gap_pixels``,
    and fills only gaps within that dilated mask. Larger gaps remain as
    ``fill_value``.

    Args:
        data: Input 2D array with NaN values for missing data.
        fill_value: Value to use for gaps larger than max_gap_pixels.
        max_gap_pixels: Maximum gap size (in pixels) to interpolate across.

    Returns:
        Array with small gaps filled; large gaps set to fill_value.
    """
    from scipy.ndimage import binary_dilation, distance_transform_edt

    result = data.copy()
    nan_mask = np.isnan(result)

    if not np.any(nan_mask):
        return result

    valid_mask = ~nan_mask
    dilated = binary_dilation(valid_mask, iterations=max_gap_pixels)
    fillable = nan_mask & dilated

    if np.any(fillable):
        # Use distance transform to find nearest valid pixel indices
        _, nearest_indices = distance_transform_edt(
            nan_mask, return_distances=True, return_indices=True
        )
        filled_values = result[tuple(nearest_indices)]
        result[fillable] = filled_values[fillable]

    # Set remaining NaNs to fill_value
    result[np.isnan(result)] = fill_value

    return result
