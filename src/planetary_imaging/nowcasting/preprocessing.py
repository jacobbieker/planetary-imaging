"""Nowcasting-specific preprocessing pipeline.

Combines shared data transforms with nowcasting-specific logic such as
temporal stacking, masking, and channel selection.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from planetary_imaging.data.transforms import (
    inverse_log_normal_transform,
    inverse_standard_normal_transform,
    log_normal_transform,
    standard_normal_transform,
)


class NowcastPreprocessor:
    """Preprocessor for nowcasting model inputs.

    Applies per-channel normalization using either log-normal or
    standard-normal transforms, depending on channel configuration.

    Args:
        channel_stats: Mapping of channel name to a dict containing
            ``"mean"``, ``"std"``, and ``"transform"`` (either
            ``"log_normal"`` or ``"standard_normal"``).
    """

    def __init__(self, channel_stats: dict[str, dict[str, Any]]) -> None:
        self._channel_stats = channel_stats

    _FORWARD_TRANSFORMS: dict[str, Any] = {
        "log_normal": log_normal_transform,
        "standard_normal": standard_normal_transform,
    }
    _INVERSE_TRANSFORMS: dict[str, Any] = {
        "log_normal": inverse_log_normal_transform,
        "standard_normal": inverse_standard_normal_transform,
    }

    def _apply(
        self,
        data: npt.NDArray[np.floating],
        channel: str,
        registry: dict[str, Any],
    ) -> npt.NDArray[np.floating]:
        """Dispatch to the correct transform function for a channel.

        Args:
            data: Input array.
            channel: Channel name, must be a key in ``channel_stats``.
            registry: Mapping of transform name to callable.

        Returns:
            Transformed array.

        Raises:
            KeyError: If ``channel`` is not found in the channel stats.
            ValueError: If the transform type is not recognized.
        """
        stats = self._channel_stats[channel]
        transform = stats["transform"]
        fn = registry.get(transform)
        if fn is None:
            msg = f"Unknown transform type: {transform!r}"
            raise ValueError(msg)
        return fn(data, mean=stats["mean"], std=stats["std"])

    def normalize(
        self,
        data: npt.NDArray[np.floating],
        channel: str,
    ) -> npt.NDArray[np.floating]:
        """Normalize a single channel using its configured transform.

        Args:
            data: Raw channel data.
            channel: Channel name, must be a key in ``channel_stats``.

        Returns:
            Normalized array.

        Raises:
            KeyError: If ``channel`` is not found in the channel stats.
            ValueError: If the transform type is not recognized.
        """
        return self._apply(data, channel, self._FORWARD_TRANSFORMS)

    def denormalize(
        self,
        data: npt.NDArray[np.floating],
        channel: str,
    ) -> npt.NDArray[np.floating]:
        """Invert normalization for a single channel.

        Args:
            data: Normalized channel data.
            channel: Channel name, must be a key in ``channel_stats``.

        Returns:
            Denormalized array in the original value domain.

        Raises:
            KeyError: If ``channel`` is not found in the channel stats.
            ValueError: If the transform type is not recognized.
        """
        return self._apply(data, channel, self._INVERSE_TRANSFORMS)
