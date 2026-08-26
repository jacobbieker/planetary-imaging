"""Satellite stems and depth-to-space modules for C3DIR.

Based on arXiv:2607.16929.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from planetary_imaging.c3dir.config import C3DIRSatelliteConfig, GFSInputConfig


class SatelliteStem(nn.Module):
    """ConvNeXt-style stem for satellite input channels.

    Applies a pointwise projection, depthwise convolution, LayerNorm, and
    an inverted bottleneck MLP (expand x4 then project back).

    Args:
        num_input_channels: Number of input channels (satellite + GFS).
        stem_dim: Output channel dimension.
        kernel_size: Kernel size for the depthwise convolution.
    """

    def __init__(
        self,
        num_input_channels: int,
        stem_dim: int = 64,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.pointwise = nn.Conv2d(num_input_channels, stem_dim, kernel_size=1)
        self.depthwise = nn.Conv2d(
            stem_dim, stem_dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=stem_dim
        )
        self.norm = nn.LayerNorm(stem_dim)
        self.linear1 = nn.Linear(stem_dim, stem_dim * 4)
        self.act = nn.GELU()
        self.linear2 = nn.Linear(stem_dim * 4, stem_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, C_in, H, W).

        Returns:
            Output tensor of shape (B, stem_dim, H, W).
        """
        x = self.pointwise(x)
        x = self.depthwise(x)
        # (B, C, H, W) -> (B, H, W, C) for LayerNorm + Linear
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.linear1(x)
        x = self.act(x)
        x = self.linear2(x)
        # (B, H, W, C) -> (B, C, H, W)
        return x.permute(0, 3, 1, 2)


class MultiSatelliteStemRegistry(nn.ModuleDict):
    """Registry of satellite stems keyed by satellite name.

    Creates one ``SatelliteStem`` per satellite configuration, where the input
    channels equal the satellite channels plus GFS channels.

    Args:
        satellite_configs: Mapping from satellite name to its config.
        gfs_config: GFS input configuration.
        stem_dim: Output channel dimension for all stems.
    """

    def __init__(
        self,
        satellite_configs: dict[str, C3DIRSatelliteConfig],
        gfs_config: GFSInputConfig,
        stem_dim: int = 64,
    ) -> None:
        stems: dict[str, SatelliteStem] = {}
        for name, sat_cfg in satellite_configs.items():
            in_channels = sat_cfg.num_channels + gfs_config.total_channels
            stems[name] = SatelliteStem(in_channels, stem_dim=stem_dim)
        super().__init__(stems)

    def forward(self, x: torch.Tensor, satellite_name: str) -> torch.Tensor:
        """Forward pass through the stem for a specific satellite.

        Args:
            x: Input tensor of shape (B, C_in, H, W).
            satellite_name: Name of the satellite to select the stem for.

        Returns:
            Output tensor of shape (B, stem_dim, H, W).
        """
        stem: SatelliteStem = self[satellite_name]  # type: ignore[assignment]
        return stem(x)


class DepthToSpace(nn.Module):
    """Reshape 2D feature channels into a 3D volume.

    Converts a tensor of shape ``(B, num_vars * num_levels, H, W)`` into
    ``(B, num_vars, num_levels, H, W)``.

    Args:
        num_vars: Number of output variables.
        num_levels: Number of vertical levels.
        num_mask_vars: Number of mask variables for split_outputs.
        num_wc_vars: Number of water content variables for split_outputs.
        num_radii_vars: Number of effective radii variables for split_outputs.
    """

    def __init__(
        self,
        num_vars: int = 9,
        num_levels: int = 80,
        num_mask_vars: int = 4,
        num_wc_vars: int = 3,
        num_radii_vars: int = 2,
    ) -> None:
        super().__init__()
        self.num_vars = num_vars
        self.num_levels = num_levels
        self.num_mask_vars = num_mask_vars
        self.num_wc_vars = num_wc_vars
        self.num_radii_vars = num_radii_vars

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape 2D channels to 3D volume.

        Args:
            x: Input tensor of shape (B, num_vars * num_levels, H, W).

        Returns:
            Output tensor of shape (B, num_vars, num_levels, H, W).
        """
        b, _c, h, w = x.shape
        return x.reshape(b, self.num_vars, self.num_levels, h, w)

    def split_outputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Split a 3D volume into masks, water content, and effective radii.

        Args:
            x: Tensor of shape (B, num_vars, num_levels, H, W).

        Returns:
            Dictionary with keys ``"masks"``, ``"water_content"``, and
            ``"effective_radii"`` containing the corresponding sub-tensors.
        """
        masks = x[:, : self.num_mask_vars]
        water_content = x[:, self.num_mask_vars : self.num_mask_vars + self.num_wc_vars]
        effective_radii = x[:, self.num_mask_vars + self.num_wc_vars :]
        return {
            "masks": masks,
            "water_content": water_content,
            "effective_radii": effective_radii,
        }
