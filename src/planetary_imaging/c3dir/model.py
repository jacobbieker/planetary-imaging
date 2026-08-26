"""C3DIR model architecture.

ConvNeXt-based U-Net for retrieving vertically-resolved 3D cloud properties
from passive satellite imager data. Based on White et al. (2026) arXiv:2607.16929.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812


class _ConvNeXtBlock(nn.Module):
    """ConvNeXt-style residual block.

    Depthwise separable convolution followed by an inverted bottleneck MLP,
    with layer normalization and GELU activation.

    Args:
        dim: Number of input and output channels.
        dropout: Dropout probability in the MLP.
    """

    def __init__(self, dim: int, dropout: float = 0.125) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ConvNeXt block with residual connection.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Output tensor of shape (B, C, H, W).
        """
        residual = x
        x = self.dwconv(x)
        # (B, C, H, W) -> (B, H, W, C)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.pwconv2(x)
        # (B, H, W, C) -> (B, C, H, W)
        x = x.permute(0, 3, 1, 2)
        return x + residual


class _EncoderLevel(nn.Module):
    """Single encoder level with optional downsampling and two ConvNeXt blocks.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        downsample: Whether to apply 2x average-pooling before the convolution.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        downsample: bool = True,
    ) -> None:
        super().__init__()
        self.downsample = nn.AvgPool2d(2) if downsample else nn.Identity()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.block1 = _ConvNeXtBlock(out_channels)
        self.block2 = _ConvNeXtBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply encoder level.

        Args:
            x: Input tensor of shape (B, C_in, H, W).

        Returns:
            Output tensor of shape (B, C_out, H/2, W/2) or (B, C_out, H, W).
        """
        x = self.downsample(x)
        x = self.proj(x)
        x = self.block1(x)
        return self.block2(x)


class _DecoderLevel(nn.Module):
    """Single decoder level with optional upsampling, skip connection, and a ConvNeXt block.

    Args:
        in_channels: Number of channels from the previous decoder level.
        skip_channels: Number of channels from the encoder skip connection.
        out_channels: Number of output channels.
        upsample: Whether to apply 2x nearest-neighbor upsampling before the skip.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int = 256,
        *,
        upsample: bool = True,
    ) -> None:
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest") if upsample else nn.Identity()
        self.proj = nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=1)
        self.block = _ConvNeXtBlock(out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Apply decoder level with skip connection.

        Args:
            x: Input tensor from previous decoder level, shape (B, C_in, H, W).
            skip: Skip connection tensor from encoder, shape (B, C_skip, H', W').

        Returns:
            Output tensor of shape (B, C_out, H', W').
        """
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.proj(x)
        return self.block(x)


class _SatelliteStem(nn.Module):
    """Initial stem block for satellite imager input.

    Args:
        in_channels: Number of input spectral channels.
        out_channels: Number of output channels.
    """

    def __init__(self, in_channels: int, out_channels: int = 64) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.block = _ConvNeXtBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stem projection and ConvNeXt block.

        Args:
            x: Input tensor of shape (B, C_in, H, W).

        Returns:
            Output tensor of shape (B, C_out, H, W).
        """
        x = self.proj(x)
        return self.block(x)


class _DepthToSpace(nn.Module):
    """Reshape flat channel dimension into a 3D volume.

    Converts (B, num_vars * num_levels, H, W) to (B, num_vars, num_levels, H, W).

    Args:
        num_vars: Number of output variables.
        num_levels: Number of vertical levels.
    """

    def __init__(self, num_vars: int, num_levels: int) -> None:
        super().__init__()
        self.num_vars = num_vars
        self.num_levels = num_levels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape flat channels to 3D volume.

        Args:
            x: Input tensor of shape (B, num_vars * num_levels, H, W).

        Returns:
            Output tensor of shape (B, num_vars, num_levels, H, W).
        """
        b, _c, h, w = x.shape
        return x.reshape(b, self.num_vars, self.num_levels, h, w)


class C3DIR(nn.Module):
    """C3DIR: Cloud 3-Dimensional Imager Retrieval model.

    ConvNeXt-based U-Net that retrieves vertically-resolved 3D cloud properties
    from passive satellite imager data. Outputs 80-level vertical profiles of
    hydrometeor masks, water contents, and effective radii.

    Args:
        in_channels: Number of input spectral/auxiliary channels.
        num_levels: Number of vertical levels (default 80, for 0-20km at 0.25km).
        num_output_vars: Number of output variables (default 9: 4 masks + 3 WC + 2 radii).
        stem_dim: Number of channels in the stem block.
        encoder_dims: Channel dimensions for each encoder level.
        decoder_dim: Channel dimension for all decoder levels.
    """

    def __init__(
        self,
        in_channels: int,
        num_levels: int = 80,
        num_output_vars: int = 9,
        stem_dim: int = 64,
        encoder_dims: tuple[int, ...] = (64, 128, 256),
        decoder_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.num_output_vars = num_output_vars

        # Stem
        self.stem = _SatelliteStem(in_channels, stem_dim)

        # Encoder: first level at full resolution, subsequent levels downsample 2x
        self.encoder_levels = nn.ModuleList()
        prev_dim = stem_dim
        for i, dim in enumerate(encoder_dims):
            self.encoder_levels.append(
                _EncoderLevel(prev_dim, dim, downsample=(i > 0))
            )
            prev_dim = dim

        # Bottleneck
        self.bottleneck = nn.Sequential(
            _ConvNeXtBlock(encoder_dims[-1]),
            _ConvNeXtBlock(encoder_dims[-1]),
        )

        # Decoder: mirrors encoder; first level fuses bottleneck + deepest skip
        # at the same resolution, subsequent levels upsample to match shallower skips
        self.decoder_levels = nn.ModuleList()
        dec_in = encoder_dims[-1]
        for j, i in enumerate(range(len(encoder_dims) - 1, -1, -1)):
            skip_ch = encoder_dims[i]
            needs_upsample = j > 0  # first decoder stays at bottleneck resolution
            self.decoder_levels.append(
                _DecoderLevel(dec_in, skip_ch, decoder_dim, upsample=needs_upsample)
            )
            dec_in = decoder_dim

        # Output projection: flat 3D volume
        self.output_proj = nn.Conv2d(
            decoder_dim, num_output_vars * num_levels, kernel_size=1
        )
        self.depth_to_space = _DepthToSpace(num_output_vars, num_levels)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run forward pass and return raw (unprocessed) output tensors.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Dictionary with keys:
                - "masks": (B, 4, num_levels, H, W) raw logits for
                  any/ice/liquid/rain hydrometeor masks.
                - "water_content": (B, 3, num_levels, H, W) raw predictions
                  for IWC/LWC/RWC.
                - "effective_radii": (B, 2, num_levels, H, W) raw predictions
                  for ice/liquid effective radii.
        """
        # Stem
        x = self.stem(x)

        # Encoder: collect skip connections
        skips: list[torch.Tensor] = []
        for level in self.encoder_levels:
            x = level(x)
            skips.append(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder: consume skips in reverse order
        for i, level in enumerate(self.decoder_levels):
            skip_idx = len(skips) - 1 - i
            x = level(x, skips[skip_idx])

        # Output projection
        x = self.output_proj(x)
        volume = self.depth_to_space(x)

        # Split into variable groups
        masks = volume[:, :4, :, :, :]
        water_content = volume[:, 4:7, :, :, :]
        effective_radii = volume[:, 7:9, :, :, :]

        return {
            "masks": masks,
            "water_content": water_content,
            "effective_radii": effective_radii,
        }

    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run forward pass with post-processing for inference.

        Applies sigmoid to masks, inverse log-scale to water content,
        and clips effective radii to physically valid ranges.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Dictionary with keys:
                - "masks": (B, 4, num_levels, H, W) probabilities in [0, 1].
                - "water_content": (B, 3, num_levels, H, W) in g/m^3, non-negative.
                - "effective_radii": (B, 2, num_levels, H, W) in micrometers,
                  ice clipped to [0, 140], liquid clipped to [0, 35].
        """
        raw = self.forward(x)

        # Masks: sigmoid for probabilities
        masks = torch.sigmoid(raw["masks"])

        # Water content: inverse log-scale w = 5e-5 * (10^w_tilde - 1)
        wc = 5e-5 * (torch.pow(10.0, raw["water_content"]) - 1.0)
        wc = F.relu(wc)

        # Effective radii: clip to valid ranges
        radii = raw["effective_radii"].clone()
        radii[:, 0, :, :, :] = radii[:, 0, :, :, :].clamp(0.0, 140.0)  # ice
        radii[:, 1, :, :, :] = radii[:, 1, :, :, :].clamp(0.0, 35.0)  # liquid

        return {
            "masks": masks,
            "water_content": wc,
            "effective_radii": radii,
        }

    @staticmethod
    def column_integrate(
        water_content: torch.Tensor,
        dz_m: float = 250.0,
    ) -> torch.Tensor:
        """Integrate water content over vertical levels to get water paths.

        Computes WP = sum(wc * dz) over the vertical dimension.

        Args:
            water_content: Tensor of shape (B, 3, num_levels, H, W) in g/m^3.
            dz_m: Vertical spacing between levels in meters.

        Returns:
            Water path tensor of shape (B, 3, H, W) in g/m^2.
        """
        return (water_content * dz_m).sum(dim=2)
