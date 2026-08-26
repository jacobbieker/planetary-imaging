"""Feature-wise Linear Modulation (FiLM) for ERA5 conditioning.

Implements the FiLM layer from Kimpara et al. (2025) arXiv:2608.20540 that learns
to affinely transform ERA5 features as a function of the time difference between
ERA5 valid time and GOES observation time, enabling the DOP+ nowcasting variant.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalTimedeltaEncoding(nn.Module):
    """Encode a scalar timedelta (in minutes) into a vector using sinusoidal positional encoding.

    Uses the standard transformer positional encoding formula applied to a scalar
    timedelta value. The encoding dimension must be even.

    Args:
        encoding_dim: Dimensionality of the output encoding. Must be even.
    """

    def __init__(self, encoding_dim: int = 64) -> None:
        super().__init__()
        if encoding_dim % 2 != 0:
            msg = f"encoding_dim must be even, got {encoding_dim}"
            raise ValueError(msg)
        self.encoding_dim = encoding_dim

        # Precompute the division terms: 10000^(2i/d) for i in range(d//2)
        div_term = torch.exp(
            torch.arange(0, encoding_dim, 2, dtype=torch.float32)
            * -(math.log(10000.0) / encoding_dim)
        )
        self.register_buffer("div_term", div_term)

    def forward(self, timedelta: torch.Tensor) -> torch.Tensor:
        """Encode timedelta values into sinusoidal positional encodings.

        Args:
            timedelta: Scalar timedelta values in minutes, shape ``(B,)``.

        Returns:
            Positional encoding of shape ``(B, encoding_dim)``.
        """
        # timedelta: (B,) -> (B, 1) for broadcasting
        td = timedelta.unsqueeze(-1).float()
        # div_term: (encoding_dim // 2,) broadcast with (B, 1)
        angles = td * self.div_term  # (B, encoding_dim // 2)

        pe = torch.zeros(
            timedelta.shape[0], self.encoding_dim, device=timedelta.device, dtype=torch.float32
        )
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        return pe


class TimedeltaMLP(nn.Module):
    """Small MLP that maps sinusoidal encoding to conditioning vectors.

    Architecture: ``Linear -> SiLU -> Linear``.

    Args:
        encoding_dim: Input dimension (from sinusoidal encoding).
        hidden_dim: Hidden layer dimension.
        output_dim: Output dimension. Defaults to ``encoding_dim`` if not provided.
    """

    def __init__(
        self,
        encoding_dim: int = 64,
        hidden_dim: int = 128,
        output_dim: int | None = None,
    ) -> None:
        super().__init__()
        if output_dim is None:
            output_dim = encoding_dim
        self.net = nn.Sequential(
            nn.Linear(encoding_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map encoding to conditioning vector.

        Args:
            x: Input tensor of shape ``(B, encoding_dim)``.

        Returns:
            Conditioning vector of shape ``(B, output_dim)``.
        """
        return self.net(x)


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation layer conditioned on timedelta.

    Learns per-channel affine transform parameters (gamma, beta) as a function
    of the timedelta between ERA5 and GOES observation times. The gamma output
    is initialized near identity via ``1 + gamma_net(encoding)``.

    Args:
        num_channels: Number of channels in the input feature map.
        encoding_dim: Dimensionality of the sinusoidal timedelta encoding.
        hidden_dim: Hidden dimension for the conditioning MLPs.
    """

    def __init__(
        self,
        num_channels: int,
        encoding_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.timedelta_encoder = SinusoidalTimedeltaEncoding(encoding_dim)
        self.gamma_net = TimedeltaMLP(encoding_dim, hidden_dim, num_channels)
        self.beta_net = TimedeltaMLP(encoding_dim, hidden_dim, num_channels)

    def forward(self, x: torch.Tensor, timedelta: torch.Tensor) -> torch.Tensor:
        """Apply FiLM conditioning to the input feature map.

        Args:
            x: Input feature map of shape ``(B, C, H, W)``.
            timedelta: Timedelta values in minutes, shape ``(B,)``.

        Returns:
            Modulated feature map of shape ``(B, C, H, W)``.
        """
        encoding = self.timedelta_encoder(timedelta)
        gamma = 1 + self.gamma_net(encoding)  # Near-identity initialization
        beta = self.beta_net(encoding)
        return gamma.unsqueeze(-1).unsqueeze(-1) * x + beta.unsqueeze(-1).unsqueeze(-1)


class ERA5Preprocessor(nn.Module):
    """Standardize ERA5 fields and apply FiLM conditioning.

    Normalizes ERA5 input fields using stored mean/std statistics, then applies
    FiLM conditioning based on the timedelta between ERA5 and GOES observation times.

    Args:
        num_era5_channels: Number of ERA5 input channels.
        encoding_dim: Dimensionality of the sinusoidal timedelta encoding.
    """

    def __init__(self, num_era5_channels: int, encoding_dim: int = 64) -> None:
        super().__init__()
        self.film = FiLMLayer(num_era5_channels, encoding_dim)
        self.register_buffer("era5_mean", torch.zeros(1, num_era5_channels, 1, 1))
        self.register_buffer("era5_std", torch.ones(1, num_era5_channels, 1, 1))

    def forward(self, era5_fields: torch.Tensor, timedelta: torch.Tensor) -> torch.Tensor:
        """Standardize ERA5 fields and apply FiLM conditioning.

        Args:
            era5_fields: ERA5 input fields of shape ``(B, C_era5, H, W)``.
            timedelta: Timedelta values in minutes, shape ``(B,)``.

        Returns:
            Conditioned ERA5 fields of shape ``(B, C_era5, H, W)``.
        """
        standardized = (era5_fields - self.era5_mean) / self.era5_std
        return self.film(standardized, timedelta)

    def set_normalization_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Update normalization buffers from training data statistics.

        Args:
            mean: Per-channel mean, broadcastable to ``(1, C, 1, 1)``.
            std: Per-channel standard deviation, broadcastable to ``(1, C, 1, 1)``.
        """
        self.era5_mean.copy_(mean.reshape(self.era5_mean.shape))
        self.era5_std.copy_(std.reshape(self.era5_std.shape))


class InputAssembler(nn.Module):
    """Assemble the full model input tensor from GOES, optional ERA5, and static fields.

    In DOP mode (no ERA5), concatenates GOES and static fields along the channel
    dimension. In DOP+ mode (with ERA5), additionally preprocesses ERA5 fields
    with FiLM conditioning and concatenates them.

    Args:
        num_goes_channels: Number of GOES input channels.
        num_static_channels: Number of static field channels
            (surface geopotential + land mask + TSI = 3).
        num_era5_channels: Number of ERA5 channels. If 0, operates in DOP mode.
        encoding_dim: Dimensionality of the sinusoidal timedelta encoding for FiLM.
    """

    def __init__(
        self,
        num_goes_channels: int = 6,
        num_static_channels: int = 3,
        num_era5_channels: int = 0,
        encoding_dim: int = 64,
    ) -> None:
        super().__init__()
        self.num_goes_channels = num_goes_channels
        self.num_static_channels = num_static_channels
        self.num_era5_channels = num_era5_channels

        if num_era5_channels > 0:
            self.era5_preprocessor = ERA5Preprocessor(num_era5_channels, encoding_dim)

    @property
    def total_channels(self) -> int:
        """Total number of output channels."""
        return self.num_goes_channels + self.num_static_channels + self.num_era5_channels

    def forward(
        self,
        goes: torch.Tensor,
        static_fields: torch.Tensor,
        era5: torch.Tensor | None = None,
        timedelta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assemble the full model input tensor.

        Args:
            goes: GOES observation tensor of shape ``(B, C_goes, H, W)``.
            static_fields: Static fields tensor of shape ``(B, C_static, H, W)``.
            era5: Optional ERA5 fields of shape ``(B, C_era5, H, W)`` for DOP+ mode.
            timedelta: Optional timedelta values in minutes, shape ``(B,)``, required
                when ``era5`` is provided.

        Returns:
            Assembled input tensor of shape ``(B, C_total, H, W)``.
        """
        if self.num_era5_channels > 0 and era5 is not None and timedelta is not None:
            era5_cond = self.era5_preprocessor(era5, timedelta)
            return torch.cat([goes, static_fields, era5_cond], dim=1)
        return torch.cat([goes, static_fields], dim=1)
