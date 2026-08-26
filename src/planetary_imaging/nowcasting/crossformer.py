"""CrossFormer model for nowcasting.

Uses shared DropPath from :mod:`planetary_imaging.nn.blocks`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from planetary_imaging.nn.blocks import DropPath


@dataclass
class CrossFormerConfig:
    """Configuration for the CrossFormer model.

    Args:
        img_size: Input image size (assumed square).
        patch_size: Patch size for embedding.
        in_channels: Number of input channels.
        embed_dim: Base embedding dimension.
        num_heads: Number of attention heads per stage.
        depths: Number of transformer blocks per stage.
        drop_path_rate: Maximum drop path rate (linearly increased).
    """

    img_size: int = 224
    patch_size: int = 4
    in_channels: int = 3
    embed_dim: int = 96
    num_heads: tuple[int, ...] = (3, 6, 12, 24)
    depths: tuple[int, ...] = (2, 2, 6, 2)
    drop_path_rate: float = 0.1


class CrossScaleEmbeddingLayer(nn.Module):
    """Cross-scale patch embedding layer.

    Embeds patches at multiple scales and merges them into a single
    representation.

    Args:
        in_channels: Number of input channels.
        embed_dim: Output embedding dimension.
        patch_size: Base patch size.
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 96,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        self.projections = nn.ModuleList([
            nn.Conv2d(in_channels, embed_dim // 2, kernel_size=patch_size, stride=patch_size),
            nn.Conv2d(
                in_channels,
                embed_dim // 2,
                kernel_size=patch_size * 2,
                stride=patch_size,
                padding=patch_size // 2,
            ),
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Embed input at multiple scales.

        Args:
            x: Input tensor of shape ``(B, C, H, W)``.

        Returns:
            Embedded tensor of shape ``(B, N, embed_dim)`` where N is the
            number of patches.
        """
        projections = [proj(x).flatten(2).transpose(1, 2) for proj in self.projections]
        x = torch.cat(projections, dim=-1)
        return self.norm(x)


class ShortDistanceAttention(nn.Module):
    """Short-distance attention module with stochastic depth.

    Args:
        dim: Input dimension.
        num_heads: Number of attention heads.
        drop_path: Drop path rate for stochastic depth.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Apply short-distance attention with residual connection.

        Args:
            x: Input tensor of shape ``(B, N, C)``.

        Returns:
            Output tensor of shape ``(B, N, C)``.
        """
        normed = self.norm(x)
        attn_out, _ = self.attn(normed, normed, normed)
        return x + self.drop_path(attn_out)
