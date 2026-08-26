"""C3DIR model for cloud-to-cloud direct irradiance retrieval.

Uses shared ConvNeXtBlock from :mod:`planetary_imaging.nn.blocks`.
"""

from __future__ import annotations

from torch import Tensor, nn

from planetary_imaging.nn.blocks import ConvNeXtBlock as _ConvNeXtBlock


class C3DIR(nn.Module):
    """C3DIR model for direct irradiance retrieval from satellite imagery.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        base_dim: Base channel dimension.
        num_blocks: Number of ConvNeXt blocks in the feature extractor.
        drop_path: Drop path rate for stochastic depth.
    """

    def __init__(
        self,
        in_channels: int = 12,
        out_channels: int = 1,
        base_dim: int = 64,
        num_blocks: int = 4,
        drop_path: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, kernel_size=3, padding=1),
            nn.GroupNorm(1, base_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[_ConvNeXtBlock(base_dim, drop_path=drop_path) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_dim, out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Run the C3DIR model on input satellite imagery.

        Args:
            x: Input tensor of shape ``(B, C, H, W)``.

        Returns:
            Predicted irradiance of shape ``(B, out_channels)``.
        """
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x)
