"""Satellite encoder for geostationary IR imagery."""

from __future__ import annotations

import torch
import torch.nn as nn

from planetary_imaging.harmonization.config import EncoderConfig


class SatelliteEncoder(nn.Module):
    """Multi-stage CNN encoder for geostationary satellite IR imagery."""

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.sat_embed = nn.Embedding(config.num_satellites, config.satellite_embed_dim)
        in_channels = config.num_abi_channels + config.num_abi_channels + config.satellite_embed_dim
        layers: list[nn.Module] = []
        for depth in config.cnn_depths:
            layers.extend([
                nn.Conv2d(in_channels, depth, config.kernel_size, config.stride, padding=1),
                nn.GroupNorm(1, depth),
                nn.SiLU(),
            ])
            in_channels = depth
        self.cnn = nn.Sequential(*layers)

    def forward(self, ir_data: torch.Tensor, channel_mask: torch.Tensor, satellite_id: torch.Tensor) -> torch.Tensor:
        """Encode satellite IR imagery into latent features."""
        b, _, h, w = ir_data.shape
        sat_emb = self.sat_embed(satellite_id)
        sat_emb = sat_emb[:, :, None, None].expand(b, -1, h, w)
        x = torch.cat([ir_data, channel_mask, sat_emb], dim=1)
        return self.cnn(x)
