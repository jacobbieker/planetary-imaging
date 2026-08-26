"""Regridding utilities for interpolating between source and target grids."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from planetary_imaging.grid.global_grid import GlobalGridSpec


@dataclasses.dataclass
class RegridWeights:
    """Precomputed sparse interpolation weights.

    Attributes:
        src_row_indices: Source grid row indices for each target point.
            Shape (num_valid_targets, 4) for bilinear (4 neighbors).
        src_col_indices: Source grid column indices.
            Shape (num_valid_targets, 4).
        weights: Interpolation weights per neighbor.
            Shape (num_valid_targets, 4).
        target_valid_mask: Boolean mask of target points with valid source data.
            Shape (num_lat, num_lon).
        target_flat_indices: Flat indices into target grid for valid points.
            Shape (num_valid_targets,).
    """

    src_row_indices: npt.NDArray[np.intp]
    src_col_indices: npt.NDArray[np.intp]
    weights: npt.NDArray[np.float64]
    target_valid_mask: npt.NDArray[np.bool_]
    target_flat_indices: npt.NDArray[np.intp]


def compute_great_circle_distance(
    lat1: npt.NDArray[np.float64],
    lon1: npt.NDArray[np.float64],
    lat2: float,
    lon2: float,
) -> npt.NDArray[np.float64]:
    """Compute great-circle angular distance in degrees.

    Uses the Vincenty formula for numerical stability.

    Args:
        lat1: Latitude(s) of first point(s) in degrees.
        lon1: Longitude(s) of first point(s) in degrees.
        lat2: Latitude of second point in degrees.
        lon2: Longitude of second point in degrees.

    Returns:
        Great-circle angular distance(s) in degrees.
    """
    lat1_rad = np.deg2rad(lat1)
    lat2_rad = np.deg2rad(lat2)
    dlon = np.deg2rad(lon1) - np.deg2rad(lon2)

    cos_lat1 = np.cos(lat1_rad)
    sin_lat1 = np.sin(lat1_rad)
    cos_lat2 = np.cos(lat2_rad)
    sin_lat2 = np.sin(lat2_rad)
    cos_dlon = np.cos(dlon)
    sin_dlon = np.sin(dlon)

    # Vincenty formula
    num = np.sqrt(
        (cos_lat2 * sin_dlon) ** 2
        + (cos_lat1 * sin_lat2 - sin_lat1 * cos_lat2 * cos_dlon) ** 2
    )
    den = sin_lat1 * sin_lat2 + cos_lat1 * cos_lat2 * cos_dlon

    return np.rad2deg(np.arctan2(num, den))  # type: ignore[return-value]


def _compute_bilinear_weights_regular(
    src_lats: npt.NDArray[np.float64],
    src_lons: npt.NDArray[np.float64],
    target_lats: npt.NDArray[np.float64],
    target_lons: npt.NDArray[np.float64],
) -> RegridWeights:
    """Compute bilinear interpolation weights for a regular source grid."""
    src_lat_min = src_lats[0]
    src_lat_max = src_lats[-1]
    src_lon_min = src_lons[0]
    src_lon_max = src_lons[-1]

    src_dlat = (src_lat_max - src_lat_min) / (len(src_lats) - 1)
    src_dlon = (src_lon_max - src_lon_min) / (len(src_lons) - 1)

    frac_row = (target_lats - src_lat_min) / src_dlat
    frac_col = (target_lons - src_lon_min) / src_dlon

    frac_row_2d, frac_col_2d = np.meshgrid(frac_row, frac_col, indexing="ij")

    valid = (
        (frac_row_2d >= 0)
        & (frac_row_2d <= len(src_lats) - 1)
        & (frac_col_2d >= 0)
        & (frac_col_2d <= len(src_lons) - 1)
    )

    target_valid_mask = valid
    flat_indices = np.where(valid.ravel())[0]

    frac_r = frac_row_2d[valid]
    frac_c = frac_col_2d[valid]

    r0 = np.clip(np.floor(frac_r).astype(np.intp), 0, len(src_lats) - 2)
    c0 = np.clip(np.floor(frac_c).astype(np.intp), 0, len(src_lons) - 2)
    r1 = r0 + 1
    c1 = c0 + 1

    dr = frac_r - r0
    dc = frac_c - c0

    w00 = (1 - dr) * (1 - dc)
    w01 = (1 - dr) * dc
    w10 = dr * (1 - dc)
    w11 = dr * dc

    n = len(flat_indices)
    src_rows = np.column_stack([r0, r0, r1, r1]).reshape(n, 4)
    src_cols = np.column_stack([c0, c1, c0, c1]).reshape(n, 4)
    weights = np.column_stack([w00, w01, w10, w11]).reshape(n, 4)

    return RegridWeights(
        src_row_indices=src_rows,
        src_col_indices=src_cols,
        weights=weights,
        target_valid_mask=target_valid_mask,
        target_flat_indices=flat_indices,
    )


def _compute_nearest_weights_regular(
    src_lats: npt.NDArray[np.float64],
    src_lons: npt.NDArray[np.float64],
    target_lats: npt.NDArray[np.float64],
    target_lons: npt.NDArray[np.float64],
) -> RegridWeights:
    """Compute nearest-neighbor interpolation weights for a regular source grid."""
    src_lat_min = src_lats[0]
    src_lat_max = src_lats[-1]
    src_lon_min = src_lons[0]
    src_lon_max = src_lons[-1]

    src_dlat = (src_lat_max - src_lat_min) / (len(src_lats) - 1)
    src_dlon = (src_lon_max - src_lon_min) / (len(src_lons) - 1)

    frac_row = (target_lats - src_lat_min) / src_dlat
    frac_col = (target_lons - src_lon_min) / src_dlon

    frac_row_2d, frac_col_2d = np.meshgrid(frac_row, frac_col, indexing="ij")

    valid = (
        (frac_row_2d >= -0.5)
        & (frac_row_2d <= len(src_lats) - 0.5)
        & (frac_col_2d >= -0.5)
        & (frac_col_2d <= len(src_lons) - 0.5)
    )

    target_valid_mask = valid
    flat_indices = np.where(valid.ravel())[0]

    frac_r = frac_row_2d[valid]
    frac_c = frac_col_2d[valid]

    nearest_r = np.clip(np.round(frac_r).astype(np.intp), 0, len(src_lats) - 1)
    nearest_c = np.clip(np.round(frac_c).astype(np.intp), 0, len(src_lons) - 1)

    n = len(flat_indices)
    src_rows = nearest_r.reshape(n, 1)
    src_cols = nearest_c.reshape(n, 1)
    weights = np.ones((n, 1), dtype=np.float64)

    return RegridWeights(
        src_row_indices=src_rows,
        src_col_indices=src_cols,
        weights=weights,
        target_valid_mask=target_valid_mask,
        target_flat_indices=flat_indices,
    )


def _compute_weights_irregular(
    src_lats: npt.NDArray[np.float64],
    src_lons: npt.NDArray[np.float64],
    target_lats: npt.NDArray[np.float64],
    target_lons: npt.NDArray[np.float64],
    target_shape: tuple[int, int],
    method: str,
) -> RegridWeights:
    """Compute interpolation weights for an irregular (2D) source grid."""
    from scipy.spatial import cKDTree  # noqa: S403

    src_lat_rad = np.deg2rad(src_lats.ravel())
    src_lon_rad = np.deg2rad(src_lons.ravel())
    src_x = np.cos(src_lat_rad) * np.cos(src_lon_rad)
    src_y = np.cos(src_lat_rad) * np.sin(src_lon_rad)
    src_z = np.sin(src_lat_rad)
    src_points = np.column_stack([src_x, src_y, src_z])

    tree = cKDTree(src_points)

    tgt_lat_2d, tgt_lon_2d = np.meshgrid(target_lats, target_lons, indexing="ij")
    tgt_lat_rad = np.deg2rad(tgt_lat_2d.ravel())
    tgt_lon_rad = np.deg2rad(tgt_lon_2d.ravel())
    tgt_x = np.cos(tgt_lat_rad) * np.cos(tgt_lon_rad)
    tgt_y = np.cos(tgt_lat_rad) * np.sin(tgt_lon_rad)
    tgt_z = np.sin(tgt_lat_rad)
    tgt_points = np.column_stack([tgt_x, tgt_y, tgt_z])

    k = 4 if method == "bilinear" else 1
    distances, indices = tree.query(tgt_points, k=k)

    if k == 1:
        distances = distances.reshape(-1, 1)
        indices = indices.reshape(-1, 1)

    valid_flat = np.all(np.isfinite(distances), axis=1)
    flat_indices = np.where(valid_flat)[0]
    target_valid_mask = valid_flat.reshape(target_shape)

    distances_valid = distances[valid_flat]
    indices_valid = indices[valid_flat]

    src_rows_flat = np.unravel_index(indices_valid, src_lats.shape)
    src_row_arr = src_rows_flat[0].astype(np.intp)
    src_col_arr = src_rows_flat[1].astype(np.intp)

    if method == "bilinear":
        eps = 1e-12
        inv_dist = 1.0 / (distances_valid + eps)
        weight_sum = inv_dist.sum(axis=1, keepdims=True)
        weights = inv_dist / weight_sum
    else:
        weights = np.ones((len(flat_indices), 1), dtype=np.float64)

    return RegridWeights(
        src_row_indices=src_row_arr,
        src_col_indices=src_col_arr,
        weights=weights,
        target_valid_mask=target_valid_mask,
        target_flat_indices=flat_indices,
    )


def compute_regrid_weights(
    src_lats: npt.NDArray[np.float64],
    src_lons: npt.NDArray[np.float64],
    target_grid: GlobalGridSpec,
    method: str = "bilinear",
) -> RegridWeights:
    """Precompute interpolation weights from source to target grid.

    Args:
        src_lats: Source grid latitudes. 1D for regular grids, 2D for irregular.
        src_lons: Source grid longitudes. 1D for regular grids, 2D for irregular.
        target_grid: Target grid specification.
        method: Interpolation method, either "bilinear" or "nearest".

    Returns:
        RegridWeights with precomputed interpolation data.

    Raises:
        ValueError: If method is not "bilinear" or "nearest".
    """
    if method not in ("bilinear", "nearest"):
        msg = f"Unknown interpolation method: {method!r}. Use 'bilinear' or 'nearest'."
        raise ValueError(msg)

    target_lats = target_grid.latitude_array()
    target_lons = target_grid.longitude_array()
    target_shape = (target_grid.num_lat, target_grid.num_lon)

    is_regular = src_lats.ndim == 1 and src_lons.ndim == 1

    if is_regular:
        if method == "bilinear":
            return _compute_bilinear_weights_regular(
                src_lats, src_lons, target_lats, target_lons,
            )
        return _compute_nearest_weights_regular(
            src_lats, src_lons, target_lats, target_lons,
        )

    return _compute_weights_irregular(
        src_lats, src_lons, target_lats, target_lons, target_shape, method
    )


def apply_regrid(
    src_data: npt.NDArray[np.float32],
    regrid_weights: RegridWeights,
    target_shape: tuple[int, int],
    fill_value: float = float("nan"),
) -> npt.NDArray[np.float32]:
    """Apply precomputed regrid weights to source data.

    Args:
        src_data: Source data array. Shape (H_src, W_src) or (C, H_src, W_src).
        regrid_weights: Precomputed regridding weights.
        target_shape: Target grid shape (num_lat, num_lon).
        fill_value: Value for target points without source data. Defaults to NaN.

    Returns:
        Regridded data. Shape (num_lat, num_lon) or (C, num_lat, num_lon).
    """
    has_channels = src_data.ndim == 3
    if has_channels:
        num_channels = src_data.shape[0]
        result = np.full(
            (num_channels, *target_shape), fill_value, dtype=np.float32
        )
        for c in range(num_channels):
            result[c] = _apply_regrid_single(
                src_data[c], regrid_weights, target_shape, fill_value
            )
    else:
        result = _apply_regrid_single(src_data, regrid_weights, target_shape, fill_value)
    return result


def _apply_regrid_single(
    src_data: npt.NDArray[np.float32],
    regrid_weights: RegridWeights,
    target_shape: tuple[int, int],
    fill_value: float,
) -> npt.NDArray[np.float32]:
    """Apply regrid weights to a single 2D source field."""
    output = np.full(target_shape, fill_value, dtype=np.float32)
    output_flat = output.ravel()

    rows = regrid_weights.src_row_indices
    cols = regrid_weights.src_col_indices
    w = regrid_weights.weights
    flat_idx = regrid_weights.target_flat_indices

    num_neighbors = w.shape[1]
    values = np.zeros(len(flat_idx), dtype=np.float64)
    for k in range(num_neighbors):
        values += w[:, k] * src_data[rows[:, k], cols[:, k]]

    output_flat[flat_idx] = values.astype(np.float32)
    return output_flat.reshape(target_shape)
