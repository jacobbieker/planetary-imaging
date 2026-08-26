"""Image preprocessing utilities for RAFT optical flow estimation.

Provides functions to convert satellite imagery into the tensor format
expected by RAFT, and to convert RAFT output back into physical units.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import torch


def _import_torch() -> tuple[object, ...]:
    """Import torch lazily to allow module loading without torch installed.

    Returns:
        Tuple of (torch module, functional module).

    Raises:
        ImportError: If torch is not installed.
    """
    import torch
    import torch.nn.functional as F  # noqa: N812

    return torch, F


def satellite_image_to_raft_tensor(
    image: NDArray[np.floating[object]],
    target_height: int = 5424,
    target_width: int = 5424,
) -> torch.Tensor:
    """Convert a single-channel satellite image to a RAFT-compatible tensor.

    Takes a normalized grayscale image and produces a 4D tensor suitable for
    RAFT inference: replicates to 3 channels, rescales to [-1, 1], and pads
    to dimensions divisible by 8.

    Args:
        image: Single-channel normalized image of shape (H, W) with values
            in [0, 1].
        target_height: Desired minimum height (used for reference; actual
            output height is the smallest multiple of 8 >= input height).
        target_width: Desired minimum width (used for reference; actual
            output width is the smallest multiple of 8 >= input width).

    Returns:
        Tensor of shape (1, 3, H', W') where H' and W' are divisible by 8,
        with values in [-1, 1].
    """
    torch_mod, F = _import_torch()

    # Rescale from [0, 1] to [-1, 1]
    rescaled = image * 2.0 - 1.0

    # Convert to tensor: (H, W) -> (1, 1, H, W)
    tensor = (
        torch_mod.as_tensor(rescaled, dtype=torch_mod.float32)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    # Replicate single channel to 3 channels: (1, 1, H, W) -> (1, 3, H, W)
    tensor = tensor.expand(-1, 3, -1, -1).contiguous()

    # Pad to dimensions divisible by 8
    _, _, h, w = tensor.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h > 0 or pad_w > 0:
        # F.pad expects (left, right, top, bottom)
        tensor = F.pad(
            tensor, (0, pad_w, 0, pad_h), mode="constant", value=-1.0,
        )

    return tensor


def flow_to_pixel_displacement(
    flow: torch.Tensor,
) -> tuple[NDArray[np.floating[object]], NDArray[np.floating[object]]]:
    """Convert RAFT flow output to pixel displacement arrays.

    Args:
        flow: RAFT output tensor of shape (1, 2, H, W) where channel 0 is
            the x (horizontal) displacement and channel 1 is the y (vertical)
            displacement, both in pixels.

    Returns:
        Tuple of (dx_pixels, dy_pixels), each a NumPy array of shape (H, W)
        representing horizontal and vertical pixel displacements respectively.
    """
    flow_np: NDArray[np.floating[object]] = flow.detach().cpu().numpy()
    dx_pixels: NDArray[np.floating[object]] = flow_np[0, 0, :, :]
    dy_pixels: NDArray[np.floating[object]] = flow_np[0, 1, :, :]
    return dx_pixels, dy_pixels


def pixel_displacement_to_scan_angle(
    dx_pixels: NDArray[np.floating[object]],
    dy_pixels: NDArray[np.floating[object]],
    x_coords: NDArray[np.floating[object]],
    y_coords: NDArray[np.floating[object]],
) -> tuple[NDArray[np.floating[object]], NDArray[np.floating[object]]]:
    """Convert pixel displacements to scan angle displacements.

    Multiplies pixel offsets by the per-pixel scan angle increment derived
    from the coordinate arrays in the ABI fixed grid projection.

    Args:
        dx_pixels: Horizontal pixel displacement array of shape (H, W).
        dy_pixels: Vertical pixel displacement array of shape (H, W).
        x_coords: 1D array of x scan angles from ABI metadata, length W.
            Must have at least 2 elements to compute pixel scale.
        y_coords: 1D array of y scan angles from ABI metadata, length H.
            Must have at least 2 elements to compute pixel scale.

    Returns:
        Tuple of (dx_rad, dy_rad), each a NumPy array of shape (H, W)
        representing displacements in scan angle radians.
    """
    # Compute pixel scale as median absolute difference between adjacent coords
    x_scale: np.floating[object] = np.median(np.abs(np.diff(x_coords)))
    y_scale: np.floating[object] = np.median(np.abs(np.diff(y_coords)))

    dx_rad = dx_pixels * float(x_scale)
    dy_rad = dy_pixels * float(y_scale)

    return dx_rad, dy_rad
