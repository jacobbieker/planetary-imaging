"""Preprocessing transforms for the GOES-East nowcasting system.

Provides per-channel normalization (log-normal for Band 4, standard-normal
for all other bands) and a high-level preprocessor that handles multi-band
ABI data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_LOG_EPS = 1e-6


def log_normal_transform(
    data: np.ndarray,
    mean: float,
    std: float,
) -> np.ndarray:
    """Apply a log-normal transform: ``(log(data + eps) - mean) / std``.

    Suitable for heavy-tailed distributions such as ABI Band 4 (visible).

    Args:
        data: Input array (any shape).
        mean: Mean of ``log(data + eps)`` computed from training data.
        std: Standard deviation of ``log(data + eps)`` from training data.

    Returns:
        Standardized log-transformed array.
    """
    return (np.log(data + _LOG_EPS) - mean) / std


def inverse_log_normal_transform(
    data: np.ndarray,
    mean: float,
    std: float,
) -> np.ndarray:
    """Invert the log-normal transform.

    Args:
        data: Standardized log-transformed array.
        mean: Mean used in the forward transform.
        std: Std used in the forward transform.

    Returns:
        Approximately reconstructed original-scale array.
    """
    return np.exp(data * std + mean) - _LOG_EPS


def standard_normal_transform(
    data: np.ndarray,
    mean: float,
    std: float,
) -> np.ndarray:
    """Apply standard normalization: ``(data - mean) / std``.

    Args:
        data: Input array (any shape).
        mean: Channel mean from training data.
        std: Channel standard deviation from training data.

    Returns:
        Standardized array.
    """
    return (data - mean) / std


def inverse_standard_normal_transform(
    data: np.ndarray,
    mean: float,
    std: float,
) -> np.ndarray:
    """Invert standard normalization.

    Args:
        data: Standardized array.
        mean: Mean used in the forward transform.
        std: Std used in the forward transform.

    Returns:
        Original-scale array.
    """
    return data * std + mean


@dataclass
class _ChannelStats:
    """Per-channel statistics used for normalization.

    Attributes:
        mean: Channel mean (or mean of log-transformed values for Band 4).
        std: Channel standard deviation (or std of log-transformed values).
        is_log: Whether the channel uses log-normal transform.
    """

    mean: float = 0.0
    std: float = 1.0
    is_log: bool = False


@dataclass
class NowcastPreprocessor:
    """Per-channel preprocessing for GOES-East ABI nowcasting data.

    Band 4 is transformed with :func:`log_normal_transform`; all other
    bands use :func:`standard_normal_transform`.

    Attributes:
        abi_bands: Tuple of ABI band numbers in channel order.
        stats: Mapping from band number to fitted channel statistics.
        climatological_means: Mapping from band number to climatological mean,
            used to fill missing data.
    """

    abi_bands: tuple[int, ...] = (4, 7, 8, 9, 10, 13)
    stats: dict[int, _ChannelStats] = field(default_factory=dict)
    climatological_means: dict[int, float] = field(default_factory=dict)

    def fit(self, data: dict[int, np.ndarray]) -> None:
        """Compute per-channel statistics from training data.

        Args:
            data: Mapping from band number to a 1-D (or flat) array of
                training-set pixel values for that band.
        """
        self.stats = {}
        self.climatological_means = {}
        for band in self.abi_bands:
            arr = data[band].ravel().astype(np.float64)
            self.climatological_means[band] = float(np.nanmean(arr))
            if band == 4:
                log_arr = np.log(arr + _LOG_EPS)
                self.stats[band] = _ChannelStats(
                    mean=float(np.nanmean(log_arr)),
                    std=float(np.nanstd(log_arr)),
                    is_log=True,
                )
            else:
                self.stats[band] = _ChannelStats(
                    mean=float(np.nanmean(arr)),
                    std=float(np.nanstd(arr)),
                    is_log=False,
                )

    def transform(self, data: dict[int, np.ndarray]) -> np.ndarray:
        """Normalize multi-band data and stack into a single array.

        Args:
            data: Mapping from band number to a 2-D ``(H, W)`` array.

        Returns:
            Array of shape ``(C, H, W)`` with ``C == len(self.abi_bands)``.
        """
        channels: list[np.ndarray] = []
        for band in self.abi_bands:
            arr = data[band].astype(np.float64)
            s = self.stats[band]
            if s.is_log:
                channels.append(log_normal_transform(arr, s.mean, s.std))
            else:
                channels.append(standard_normal_transform(arr, s.mean, s.std))
        return np.stack(channels, axis=0)

    def inverse_transform(self, normalized: np.ndarray) -> dict[int, np.ndarray]:
        """Invert normalization, returning per-band arrays.

        Args:
            normalized: Array of shape ``(C, H, W)``.

        Returns:
            Mapping from band number to the original-scale ``(H, W)`` array.
        """
        result: dict[int, np.ndarray] = {}
        for i, band in enumerate(self.abi_bands):
            s = self.stats[band]
            if s.is_log:
                result[band] = inverse_log_normal_transform(normalized[i], s.mean, s.std)
            else:
                result[band] = inverse_standard_normal_transform(normalized[i], s.mean, s.std)
        return result

    def fill_missing(self, data: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
        """Replace NaN values with climatological means.

        Args:
            data: Mapping from band number to an array that may contain NaNs.

        Returns:
            New mapping with NaNs replaced by the climatological mean for
            each band.
        """
        filled: dict[int, np.ndarray] = {}
        for band in self.abi_bands:
            arr = data[band].copy()
            arr[np.isnan(arr)] = self.climatological_means[band]
            filled[band] = arr
        return filled
