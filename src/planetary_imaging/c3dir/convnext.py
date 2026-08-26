"""ConvNeXt-based encoder-decoder architecture for C3DIR.

Uses shared ConvNeXtBlock building block from :mod:`planetary_imaging.nn.blocks`.
"""

from __future__ import annotations

from torch import Tensor, nn

from planetary_imaging.nn.blocks import ConvNeXtBlock


class EncoderLevel(nn.Module):
    """Encoder level consisting of a downsampling layer followed by ConvNeXt blocks.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        num_blocks: Number of ConvNeXt blocks in this level.
        drop_path: Drop path rate for stochastic depth.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 2,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.GroupNorm(1, out_channels),
        )
        self.blocks = nn.Sequential(
            *[ConvNeXtBlock(out_channels, drop_path=drop_path) for _ in range(num_blocks)]
        )

    def forward(self, x: Tensor) -> Tensor:
        """Downsample and process through ConvNeXt blocks.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``.

        Returns:
            Output tensor of shape ``(B, C_out, H/2, W/2)``.
        """
        x = self.downsample(x)
        return self.blocks(x)


class DecoderLevel(nn.Module):
    """Decoder level consisting of an upsampling layer followed by ConvNeXt blocks.

    Args:
        in_channels: Number of input channels (including skip connection).
        out_channels: Number of output channels.
        num_blocks: Number of ConvNeXt blocks in this level.
        drop_path: Drop path rate for stochastic depth.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 2,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.GroupNorm(1, out_channels),
        )
        self.blocks = nn.Sequential(
            *[ConvNeXtBlock(out_channels, drop_path=drop_path) for _ in range(num_blocks)]
        )

    def forward(self, x: Tensor) -> Tensor:
        """Upsample and process through ConvNeXt blocks.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``.

        Returns:
            Output tensor of shape ``(B, C_out, 2*H, 2*W)``.
        """
        x = self.upsample(x)
        return self.blocks(x)


class AsymmetricUNet(nn.Module):
    """Asymmetric U-Net using ConvNeXt blocks.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        base_dim: Base number of channels for the first encoder level.
        num_levels: Number of encoder/decoder levels.
        drop_path: Drop path rate for stochastic depth.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_dim: int = 64,
        num_levels: int = 4,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, kernel_size=3, padding=1),
            nn.GroupNorm(1, base_dim),
        )

        dims = [base_dim * (2**i) for i in range(num_levels)]

        self.encoders = nn.ModuleList()
        for i in range(num_levels - 1):
            self.encoders.append(EncoderLevel(dims[i], dims[i + 1], drop_path=drop_path))

        self.decoders = nn.ModuleList()
        for i in range(num_levels - 2, -1, -1):
            self.decoders.append(DecoderLevel(dims[i + 1], dims[i], drop_path=drop_path))

        self.head = nn.Conv2d(base_dim, out_channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """Process input through the asymmetric U-Net.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``.

        Returns:
            Output tensor of shape ``(B, C_out, H, W)``.
        """
        x = self.stem(x)
        for encoder in self.encoders:
            x = encoder(x)

        for decoder in self.decoders:
            x = decoder(x)

        return self.head(x)
