"""Asymmetric U-Net for C3DIR.

Implements an encoder-heavy, decoder-light U-Net architecture with ConvNeXt
blocks as described in arXiv:2607.16929.  The encoder uses increasing channel
dimensions while the decoder maintains a constant channel width, yielding a
spatially-preserved feature map suitable for dense per-pixel regression.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from planetary_imaging.c3dir.convnext import ConvNeXtBlock


class EncoderLevel(nn.Module):
    """Single encoder level consisting of optional pooling, projection, and ConvNeXt blocks.

    Args:
        in_dim: Number of input channels.
        out_dim: Number of output channels.
        num_blocks: Number of ConvNeXt blocks.
        first_level: If ``True``, skip the initial average-pool down-sampling.
        kernel_size: Kernel size forwarded to each ConvNeXt block.
        dropout: Dropout probability forwarded to each ConvNeXt block.
        drop_path: DropPath probability forwarded to each ConvNeXt block.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_blocks: int = 2,
        first_level: bool = False,
        kernel_size: int = 5,
        dropout: float = 0.125,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.pool = None if first_level else nn.AvgPool2d(2)
        self.proj = (
            nn.Conv2d(in_dim, out_dim, kernel_size=1) if in_dim != out_dim else nn.Identity()
        )
        self.blocks = nn.Sequential(
            *[
                ConvNeXtBlock(
                    out_dim,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    drop_path=drop_path,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode one level, returning features for the skip connection.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``.

        Returns:
            Output tensor of shape ``(B, C_out, H/2, W/2)`` (or ``(B, C_out, H, W)``
            for the first level).
        """
        if self.pool is not None:
            x = self.pool(x)
        x = self.proj(x)
        return self.blocks(x)


class DecoderLevel(nn.Module):
    """Single decoder level: upsample, concatenate skip, project, and refine.

    Args:
        in_dim: Number of channels from the level below (before upsampling).
        skip_dim: Number of channels in the skip connection from the encoder.
        out_dim: Number of output channels.
        kernel_size: Kernel size forwarded to the ConvNeXt block.
        dropout: Dropout probability forwarded to the ConvNeXt block.
        drop_path: DropPath probability forwarded to the ConvNeXt block.
    """

    def __init__(
        self,
        in_dim: int,
        skip_dim: int,
        out_dim: int = 256,
        kernel_size: int = 5,
        dropout: float = 0.125,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.proj = nn.Conv2d(in_dim + skip_dim, out_dim, kernel_size=1)
        self.block = ConvNeXtBlock(
            out_dim,
            kernel_size=kernel_size,
            dropout=dropout,
            drop_path=drop_path,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Decode one level by fusing upsampled features with the encoder skip.

        Args:
            x: Feature map from the level below, shape ``(B, C_in, H, W)``.
            skip: Encoder skip feature map, shape ``(B, C_skip, 2H, 2W)``.

        Returns:
            Decoded feature map, shape ``(B, C_out, 2H, 2W)``.
        """
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.proj(x)
        return self.block(x)


class AsymmetricUNet(nn.Module):
    """Asymmetric U-Net backbone for C3DIR.

    The encoder widens channels at each level while the decoder keeps a
    constant channel dimension, producing a dense feature volume at the
    original spatial resolution.

    Args:
        in_channels: Number of input image channels.
        encoder_dims: Channel dimensions for each encoder level.
        decoder_dim: Constant channel dimension used in every decoder level.
        encoder_blocks: Number of ConvNeXt blocks per encoder level.
        kernel_size: Kernel size forwarded to all ConvNeXt blocks.
        dropout: Dropout probability forwarded to all ConvNeXt blocks.
        drop_path: DropPath probability forwarded to all ConvNeXt blocks.
    """

    def __init__(
        self,
        in_channels: int,
        encoder_dims: tuple[int, ...] = (64, 128, 256),
        decoder_dim: int = 256,
        encoder_blocks: int = 2,
        kernel_size: int = 5,
        dropout: float = 0.125,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Conv2d(in_channels, encoder_dims[0], kernel_size=1)

        # --- Encoder ---
        self.encoders = nn.ModuleList()
        for i, dim in enumerate(encoder_dims):
            prev_dim = encoder_dims[i - 1] if i > 0 else encoder_dims[0]
            self.encoders.append(
                EncoderLevel(
                    in_dim=prev_dim,
                    out_dim=dim,
                    num_blocks=encoder_blocks,
                    first_level=(i == 0),
                    kernel_size=kernel_size,
                    dropout=dropout,
                    drop_path=drop_path,
                )
            )

        # --- Bottleneck (pool to one level deeper than the encoder) ---
        self.bottleneck_pool = nn.AvgPool2d(2)
        self.bottleneck = nn.Sequential(
            ConvNeXtBlock(encoder_dims[-1], kernel_size=kernel_size, dropout=dropout,
                          drop_path=drop_path),
            ConvNeXtBlock(encoder_dims[-1], kernel_size=kernel_size, dropout=dropout,
                          drop_path=drop_path),
        )

        # --- Decoder (reverse order, constant width) ---
        self.decoders = nn.ModuleList()
        num_levels = len(encoder_dims)
        for i in range(num_levels):
            # i == 0 corresponds to the deepest decoder level
            if i == 0:
                dec_in = encoder_dims[-1]  # from bottleneck
            else:
                dec_in = decoder_dim  # previous decoder output
            skip_dim = encoder_dims[num_levels - 1 - i]
            self.decoders.append(
                DecoderLevel(
                    in_dim=dec_in,
                    skip_dim=skip_dim,
                    out_dim=decoder_dim,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    drop_path=drop_path,
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the full encoder-bottleneck-decoder forward pass.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``.

        Returns:
            Feature tensor of shape ``(B, decoder_dim, H, W)``.
        """
        x = self.input_proj(x)

        # Encoder: collect skip connections
        skips: list[torch.Tensor] = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)

        # Bottleneck (one level deeper than the encoder)
        x = self.bottleneck_pool(x)
        x = self.bottleneck(x)

        # Decoder: consume skips in reverse (deepest first)
        for i, decoder in enumerate(self.decoders):
            skip_idx = len(skips) - 1 - i
            x = decoder(x, skips[skip_idx])

        return x
