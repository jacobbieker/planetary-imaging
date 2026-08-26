"""Reusable data normalization transforms for satellite imagery.

Provides log-normal and standard-normal transforms used across
multiple model pipelines (nowcasting, c3dir, etc.).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def log_normal_transform(
    data: npt.NDArray[np.floating],
    mean: float = 0.0,
    std: float = 1.0,
    epsilon: float = 1e-6,
) -> npt.NDArray[np.floating]:
    """Apply log-normal transform: standardize(log(data + epsilon)).

    Args:
        data: Input array of non-negative values.
        mean: Mean used for standardization after the log step.
        std: Standard deviation used for standardization after the log step.
        epsilon: Small constant added before taking the log to avoid log(0).

    Returns:
        Transformed array with the same dtype as the input.
    """
    log_data = np.log(data + epsilon)
    return (log_data - mean) / std


def inverse_log_normal_transform(
    data: npt.NDArray[np.floating],
    mean: float = 0.0,
    std: float = 1.0,
    epsilon: float = 1e-6,
) -> npt.NDArray[np.floating]:
    """Invert log-normal transform.

    Recovers the original values from a log-normal transformed array by
    reversing standardization and then exponentiating.

    Args:
        data: Log-normal transformed array.
        mean: Mean that was used during the forward transform.
        std: Standard deviation that was used during the forward transform.
        epsilon: Epsilon that was used during the forward transform.

    Returns:
        Recovered array with values in the original domain.
    """
    return np.exp(data * std + mean) - epsilon


def standard_normal_transform(
    data: npt.NDArray[np.floating],
    mean: float,
    std: float,
) -> npt.NDArray[np.floating]:
    """Apply standard normalization: (data - mean) / std.

    Args:
        data: Input array.
        mean: Population or sample mean to subtract.
        std: Population or sample standard deviation to divide by.

    Returns:
        Standardized array with the same dtype as the input.
    """
    return (data - mean) / std


def inverse_standard_normal_transform(
    data: npt.NDArray[np.floating],
    mean: float,
    std: float,
) -> npt.NDArray[np.floating]:
    """Invert standard normalization: data * std + mean.

    Args:
        data: Standardized array.
        mean: Mean that was used during the forward transform.
        std: Standard deviation that was used during the forward transform.

    Returns:
        Array with values restored to the original scale.
    """
    return data * std + mean
