"""IR decoder for reconstructing geostationary satellite imagery from latent states."""

from __future__ import annotations

import torch
import torch.nn as nn

from planetary_imaging.harmonization.config import DecoderConfig, RSSMConfig


class IRDecoder(nn.Module):
    """Multi-stage transposed CNN decoder for IR imagery reconstruction."""

    def __init__(self, config: DecoderConfig, rssm_config: RSSMConfig, num_output_channels: int = 10) -> None:
        super().__init__()
        self.config = config
        self.num_output_channels = num_output_channels
        in_channels = rssm_config.deter_dim + rssm_config.stoch_dim * rssm_config.stoch_discrete
        layers: list[nn.Module] = []
        for depth in config.cnn_depths:
            layers.extend([
                nn.ConvTranspose2d(in_channels, depth, 4, stride=2, padding=1),
                nn.GroupNorm(1, depth),
                nn.SiLU(),
            ])
            in_channels = depth
        self.deconv = nn.Sequential(*layers)
        self.head = nn.Conv2d(config.cnn_depths[-1], num_output_channels, kernel_size=1)

    def forward(self, deter: torch.Tensor, stoch: torch.Tensor) -> torch.Tensor:
        """Decode RSSM state into IR imagery."""
        x = torch.cat([deter, stoch], dim=1)
        x = self.deconv(x)
        return self.head(x)
