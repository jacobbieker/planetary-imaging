"""Harmonization pipeline for processing geostationary IR data."""

from __future__ import annotations

import torch

from planetary_imaging.harmonization.config import ModelConfig
from planetary_imaging.harmonization.model import DreamerWorldModel


class HarmonizationPipeline:
    """Pipeline for harmonizing geostationary satellite IR imagery."""

    def __init__(self, model: DreamerWorldModel, config: ModelConfig, patch_size: int = 64, stride: int = 56) -> None:
        self.model = model
        self.config = config
        self.patch_size = patch_size
        self.stride = stride

    @torch.no_grad()
    def process_time_range(self, ir_data: torch.Tensor, channel_mask: torch.Tensor, satellite_id: torch.Tensor) -> torch.Tensor:
        """Process a time range of satellite data through the harmonization pipeline."""
        b, t, c, h, w = ir_data.shape
        device = ir_data.device
        all_outputs = []
        for step in range(t):
            patches, positions = self._tile_to_patches(ir_data[:, step])
            mask_patches, _ = self._tile_to_patches(channel_mask[:, step])
            pred_patches = []
            for p_idx in range(patches.shape[1]):
                result = self.model.predict(ir_data=patches[:, p_idx], channel_mask=mask_patches[:, p_idx], satellite_id=satellite_id[:, step])
                pred_patches.append(result["prediction"])
            pred_stack = torch.stack(pred_patches, dim=1)
            output = self._stitch_patches(pred_stack, positions, h, w, device)
            all_outputs.append(output)
        return torch.stack(all_outputs, dim=1)

    def _tile_to_patches(self, image: torch.Tensor) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Tile an image into overlapping patches."""
        _, _, h, w = image.shape
        ps = self.patch_size
        s = self.stride
        positions: list[tuple[int, int]] = []
        patches_list: list[torch.Tensor] = []
        for i in range(0, h - ps + 1, s):
            for j in range(0, w - ps + 1, s):
                patch = image[:, :, i : i + ps, j : j + ps]
                patches_list.append(patch)
                positions.append((i, j))
        if len(positions) == 0:
            padded = torch.zeros(image.shape[0], image.shape[1], ps, ps, device=image.device)
            padded[:, :, :h, :w] = image
            return padded.unsqueeze(1), [(0, 0)]
        patches = torch.stack(patches_list, dim=1)
        return patches, positions

    def _stitch_patches(self, patches: torch.Tensor, positions: list[tuple[int, int]], h: int, w: int, device: torch.device) -> torch.Tensor:
        """Stitch overlapping patches back together using overlap averaging."""
        b, _, c, ps, _ = patches.shape
        output = torch.zeros(b, c, h, w, device=device)
        count = torch.zeros(b, 1, h, w, device=device)
        for idx, (i, j) in enumerate(positions):
            output[:, :, i : i + ps, j : j + ps] += patches[:, idx]
            count[:, :, i : i + ps, j : j + ps] += 1.0
        count = count.clamp(min=1.0)
        return output / count
