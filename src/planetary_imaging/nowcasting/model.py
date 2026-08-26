"""GOES-East nowcasting encoder-decoder model.

Provides :class:`GOESNowcaster`, a self-contained convolutional encoder-decoder
network for deterministic nowcasting of 6 GOES ABI channels over 0-6 hour lead
times. Supports both DOP (9-channel) and DOP+ (57-channel) input variants.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn


class _EncoderBlock(nn.Module):
    """Single encoder stage: strided downsample followed by a 3x3 conv."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        """Initialise an encoder block.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels.
            stride: Spatial downsampling factor (also used as kernel size for
                the first convolution).
        """
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=stride, stride=stride),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the encoder block.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``.

        Returns:
            Output tensor of shape ``(B, C_out, H // stride, W // stride)``.
        """
        return self.block(x)


class _DecoderBlock(nn.Module):
    """Single decoder stage: upsample, concatenate skip, then 3x3 conv."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        """Initialise a decoder block.

        Args:
            in_channels: Number of channels from the deeper decoder stage.
            skip_channels: Number of channels from the corresponding encoder skip.
            out_channels: Number of output feature channels.
        """
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(
                out_channels + skip_channels, out_channels, kernel_size=3, stride=1, padding=1
            ),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Run the decoder block.

        Args:
            x: Input tensor from the deeper stage, shape ``(B, C_in, H, W)``.
            skip: Skip-connection tensor from the encoder, shape
                ``(B, C_skip, 2H, 2W)``.

        Returns:
            Output tensor of shape ``(B, C_out, 2H, 2W)``.
        """
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class GOESNowcaster(nn.Module):
    """Encoder-decoder network for GOES-East nowcasting.

    The architecture consists of four encoder stages that progressively
    downsample the input by a total factor of 32 (strides 4, 2, 2, 2) and four
    symmetric decoder stages that upsample back to the original resolution via
    transposed convolutions and skip connections.

    The model outputs 6 channels corresponding to the 6 ABI bands being
    forecast.

    Args:
        in_channels: Number of input channels. Use 9 for DOP (6 ABI + 3 static)
            or 57 for DOP+ (6 ABI + 3 static + 48 ERA5).
    """

    ENCODER_DIMS: list[int] = [64, 128, 256, 512]
    ENCODER_STRIDES: list[int] = [4, 2, 2, 2]
    OUTPUT_CHANNELS: int = 6

    def __init__(self, in_channels: int = 9) -> None:
        """Initialise the GOESNowcaster.

        Args:
            in_channels: Number of input channels. Defaults to 9 (DOP variant).
        """
        super().__init__()
        self.in_channels = in_channels

        # Build encoder
        encoder_stages: list[_EncoderBlock] = []
        ch_in = in_channels
        for dim, stride in zip(self.ENCODER_DIMS, self.ENCODER_STRIDES, strict=True):
            encoder_stages.append(_EncoderBlock(ch_in, dim, stride))
            ch_in = dim
        self.encoders = nn.ModuleList(encoder_stages)

        # Build decoder (reverse order of encoder dims)
        decoder_stages: list[_DecoderBlock] = []
        reversed_dims = list(reversed(self.ENCODER_DIMS))
        for i in range(len(reversed_dims) - 1):
            in_ch = reversed_dims[i]
            skip_ch = reversed_dims[i + 1]
            out_ch = reversed_dims[i + 1]
            decoder_stages.append(_DecoderBlock(in_ch, skip_ch, out_ch))
        # Final decoder stage: upsample from 64 to 64, skip from input (in_channels)
        decoder_stages.append(
            _DecoderBlock(self.ENCODER_DIMS[0], in_channels, self.ENCODER_DIMS[0])
        )
        self.decoders = nn.ModuleList(decoder_stages)

        # Final projection to output channels
        self.head = nn.Conv2d(self.ENCODER_DIMS[0], self.OUTPUT_CHANNELS, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a single forward pass through the network.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``. ``H`` and ``W`` must
                be divisible by 32.

        Returns:
            Predictions of shape ``(B, 6, H, W)``.
        """
        _, _, h, w = x.shape
        if h % 32 != 0 or w % 32 != 0:
            msg = f"Spatial dims must be divisible by 32, got ({h}, {w})"
            raise ValueError(msg)

        # Encoder: collect skip connections (including the original input)
        skips: list[torch.Tensor] = [x]
        out = x
        for encoder in self.encoders:
            out = encoder(out)
            skips.append(out)

        # Decoder: consume skips in reverse (skip the bottleneck itself)
        out = skips.pop()  # bottleneck
        for decoder in self.decoders:
            skip = skips.pop()
            out = decoder(out, skip)

        return self.head(out)

    def predict_sequence(
        self,
        initial_goes: torch.Tensor,
        static_fields: torch.Tensor,
        era5_sequence: torch.Tensor | None = None,
        n_steps: int = 6,
        variant: Literal["dop", "dop+"] = "dop",
    ) -> list[torch.Tensor]:
        """Generate an autoregressive forecast sequence.

        At each step the model predicts the next GOES state. The predicted
        6-channel output is fed back as the GOES input for the subsequent step.

        Args:
            initial_goes: Initial GOES observation, shape ``(B, 6, H, W)``.
            static_fields: Static geographic fields, shape ``(B, 3, H, W)``.
            era5_sequence: ERA5 reanalysis fields for each step. Required when
                ``variant="dop+"``. Shape ``(B, n_steps, 48, H, W)``.
            n_steps: Number of forecast steps to produce. Defaults to 6.
            variant: Model variant, either ``"dop"`` (9-channel input) or
                ``"dop+"`` (57-channel input). Defaults to ``"dop"``.

        Returns:
            List of ``n_steps`` tensors, each of shape ``(B, 6, H, W)``.

        Raises:
            ValueError: If ``variant="dop+"`` and ``era5_sequence`` is None.
        """
        if variant == "dop+" and era5_sequence is None:
            msg = "era5_sequence is required for the DOP+ variant"
            raise ValueError(msg)

        predictions: list[torch.Tensor] = []
        current_goes = initial_goes

        for step in range(n_steps):
            if variant == "dop+":
                assert era5_sequence is not None  # noqa: S101
                era5_step = era5_sequence[:, step, :, :, :]
                model_input = torch.cat([current_goes, static_fields, era5_step], dim=1)
            else:
                model_input = torch.cat([current_goes, static_fields], dim=1)

            pred = self.forward(model_input)
            predictions.append(pred)
            current_goes = pred

        return predictions
