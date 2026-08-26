"""RAFT-based dense optical flow estimation for satellite imagery.

Wraps torchvision's RAFT model with satellite-specific preprocessing,
tiled inference for large images, and overlap-and-blend stitching.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from planetary_imaging.optical_flow.preprocessing import satellite_image_to_raft_tensor

if TYPE_CHECKING:
    import torch


def _torch_available() -> bool:
    """Check whether PyTorch and torchvision are importable.

    Returns:
        True if both ``torch`` and ``torchvision`` can be imported.
    """
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError:
        return False
    else:
        return True


class RAFTFlowEstimator:
    """Dense optical flow estimator using torchvision's RAFT model.

    Handles satellite-specific concerns:
    - Single-channel to 3-channel replication
    - Tiled inference for full-disk images (5424x5424) that exceed GPU memory
    - Overlap-and-blend for tile boundaries using cosine weights

    Attributes:
        device: The torch device used for inference.
        tile_size: Side length of each square tile in pixels.
        tile_overlap: Overlap between adjacent tiles in pixels.
        num_iterations: Number of RAFT refinement iterations.
    """

    def __init__(
        self,
        model_variant: str = "large",
        weights: str = "C_T_SKHT_V2",
        device: str | None = None,
        tile_size: int = 512,
        tile_overlap: int = 64,
        num_iterations: int = 20,
    ) -> None:
        """Initialize the RAFT flow estimator.

        Args:
            model_variant: RAFT variant, either ``"large"`` or ``"small"``.
            weights: Pretrained weight identifier. For RAFT-Large the default
                is ``"C_T_SKHT_V2"``; for RAFT-Small use ``"C_T_V2"``.
            device: Torch device string (e.g. ``"cuda"``, ``"cpu"``). If
                ``None``, auto-detects in order: cuda > mps > cpu.
            tile_size: Side length of each square inference tile in pixels.
            tile_overlap: Number of pixels overlapping between adjacent tiles.
            num_iterations: Number of RAFT iterative refinement steps.
        """
        import torch
        from torchvision.models.optical_flow import (
            Raft_Large_Weights,
            Raft_Small_Weights,
            raft_large,
            raft_small,
        )

        # Auto-detect device
        if device is not None:
            self.device: torch.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        self.tile_size: int = tile_size
        self.tile_overlap: int = tile_overlap
        self.num_iterations: int = num_iterations

        # Load model
        if model_variant == "large":
            weight_enum = Raft_Large_Weights[weights]
            self._model: torch.nn.Module = raft_large(
                weights=weight_enum,
            ).to(self.device)
        elif model_variant == "small":
            weight_enum = Raft_Small_Weights[weights]
            self._model = raft_small(
                weights=weight_enum,
            ).to(self.device)
        else:
            msg = (
                f"Unknown model_variant: {model_variant!r}. "
                "Use 'large' or 'small'."
            )
            raise ValueError(msg)

        self._model.eval()

    def estimate_flow(
        self,
        image1: NDArray[np.floating[object]],
        image2: NDArray[np.floating[object]],
    ) -> tuple[NDArray[np.floating[object]], NDArray[np.floating[object]]]:
        """Estimate dense optical flow between two images.

        Splits images into overlapping tiles, runs RAFT on each tile pair,
        and blends the results using cosine weights.

        Args:
            image1: First image, shape (H, W), float32 values in [0, 1].
            image2: Second image, shape (H, W), float32 values in [0, 1].

        Returns:
            Tuple of (flow_x, flow_y), each shape (H, W) in pixel units.
            flow_x is horizontal displacement; flow_y is vertical.
        """
        h, w = image1.shape
        tile_size = self.tile_size
        overlap = self.tile_overlap
        stride = tile_size - overlap

        # Determine tile grid
        n_tiles_y = max(1, (h - overlap + stride - 1) // stride)
        n_tiles_x = max(1, (w - overlap + stride - 1) // stride)

        # Accumulators for blended output
        flow_accum = np.zeros((2, h, w), dtype=np.float64)
        weight_accum = np.zeros((h, w), dtype=np.float64)

        for ty in range(n_tiles_y):
            for tx in range(n_tiles_x):
                # Compute tile boundaries
                y_start = min(ty * stride, max(0, h - tile_size))
                x_start = min(tx * stride, max(0, w - tile_size))
                y_end = min(y_start + tile_size, h)
                x_end = min(x_start + tile_size, w)

                tile_h = y_end - y_start
                tile_w = x_end - x_start

                # Extract tiles
                tile1 = image1[y_start:y_end, x_start:x_end]
                tile2 = image2[y_start:y_end, x_start:x_end]

                # Preprocess tiles
                t1 = satellite_image_to_raft_tensor(tile1).to(
                    self.device,
                )
                t2 = satellite_image_to_raft_tensor(tile2).to(
                    self.device,
                )

                # Run RAFT
                flow_tile = self._estimate_flow_tile(t1, t2)

                # Extract flow for the original tile region (before pad)
                flow_np = flow_tile.detach().cpu().numpy()
                flow_np = flow_np[0, :, :tile_h, :tile_w]

                # Build blend weights
                blend_w = self._build_cosine_blend_weights(
                    tile_h, tile_w, overlap,
                )

                # Accumulate
                flow_accum[0, y_start:y_end, x_start:x_end] += (
                    flow_np[0] * blend_w
                )
                flow_accum[1, y_start:y_end, x_start:x_end] += (
                    flow_np[1] * blend_w
                )
                weight_accum[y_start:y_end, x_start:x_end] += blend_w

        # Normalize by accumulated weights
        mask = weight_accum > 0
        flow_accum[0][mask] /= weight_accum[mask]
        flow_accum[1][mask] /= weight_accum[mask]

        flow_x = flow_accum[0].astype(np.float32)
        flow_y = flow_accum[1].astype(np.float32)

        return flow_x, flow_y

    def _estimate_flow_tile(
        self,
        tile1: torch.Tensor,
        tile2: torch.Tensor,
    ) -> torch.Tensor:
        """Run RAFT inference on a single tile pair.

        Args:
            tile1: First tile tensor of shape (1, 3, tile_h, tile_w).
            tile2: Second tile tensor of shape (1, 3, tile_h, tile_w).

        Returns:
            Flow tensor of shape (1, 2, tile_h, tile_w) representing the
            best (final iteration) flow estimate.
        """
        import torch

        with torch.no_grad():
            flow_predictions: list[torch.Tensor] = self._model(
                tile1,
                tile2,
                num_flow_updates=self.num_iterations,
            )
        # Return the last (best) flow prediction
        return flow_predictions[-1]

    @staticmethod
    def _build_cosine_blend_weights(
        tile_h: int,
        tile_w: int,
        overlap: int,
    ) -> NDArray[np.floating[object]]:
        """Build 2D cosine blend weights for overlap-and-blend tiling.

        Creates a weight map that is 1.0 in the center of the tile and
        ramps smoothly to 0 at the edges within the overlap region,
        using a cosine taper.

        Args:
            tile_h: Height of the tile in pixels.
            tile_w: Width of the tile in pixels.
            overlap: Size of the overlap region in pixels on each edge.

        Returns:
            2D array of shape (tile_h, tile_w) with values in [0, 1].
        """
        if overlap <= 0:
            return np.ones((tile_h, tile_w), dtype=np.float64)

        def _cosine_ramp_1d(
            length: int,
            ramp: int,
        ) -> NDArray[np.floating[object]]:
            weights = np.ones(length, dtype=np.float64)
            effective_ramp = min(ramp, length // 2)
            if effective_ramp > 0:
                t = np.arange(effective_ramp) / effective_ramp
                ramp_up = 0.5 * (1.0 - np.cos(np.pi * t))
                weights[:effective_ramp] = ramp_up
                weights[-effective_ramp:] = ramp_up[::-1]
            return weights

        w_y = _cosine_ramp_1d(tile_h, overlap)
        w_x = _cosine_ramp_1d(tile_w, overlap)

        return np.outer(w_y, w_x)

    def estimate_flow_batch(
        self,
        image_pairs: list[
            tuple[
                NDArray[np.floating[object]],
                NDArray[np.floating[object]],
            ]
        ],
    ) -> list[
        tuple[
            NDArray[np.floating[object]],
            NDArray[np.floating[object]],
        ]
    ]:
        """Estimate optical flow for a batch of image pairs.

        Convenience method that calls :meth:`estimate_flow` for each pair.

        Args:
            image_pairs: List of (image1, image2) tuples. Each image is
                a float32 array of shape (H, W) with values in [0, 1].

        Returns:
            List of (flow_x, flow_y) tuples, one per input pair.
        """
        return [
            self.estimate_flow(im1, im2) for im1, im2 in image_pairs
        ]
