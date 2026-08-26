"""Shared neural network building blocks for planetary imaging models.

This module provides reusable building blocks used across multiple model
architectures, including DropPath (stochastic depth) and ConvNeXt blocks.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DropPath(nn.Module):
    """Stochastic depth — drops entire residual branches with a given probability.

    During training, each sample in the batch is independently dropped (set to
    zero) with probability ``drop_prob``. During evaluation, the input is
    returned unchanged.

    Args:
        drop_prob: Probability of dropping the path. Must be in [0, 1].
            Defaults to 0.0 (identity).
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        """Apply stochastic depth to the input tensor.

        Args:
            x: Input tensor of arbitrary shape, where the first dimension is
                the batch dimension.

        Returns:
            The input tensor with randomly zeroed-out samples during training,
            or the unmodified input during evaluation.
        """
        if self.drop_prob == 0.0 or not self.training:
            return x
        if self.drop_prob == 1.0:
            return torch.zeros_like(x)

        keep_prob = 1.0 - self.drop_prob
        # Shape (B, 1, 1, ...) to broadcast across spatial/channel dims
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        return x / keep_prob * random_tensor

    def extra_repr(self) -> str:
        """Return a string representation of the module's parameters."""
        return f"drop_prob={self.drop_prob}"


class ConvNeXtBlock(nn.Module):
    """ConvNeXt block with depthwise convolution, layer norm, and MLP.

    Architecture: 5x5 depthwise conv -> LayerNorm (channel-last) ->
    Linear expand (4x) -> GELU -> Dropout -> Linear project -> DropPath ->
    residual connection.

    Args:
        dim: Number of input and output channels.
        drop_path: Drop path rate for stochastic depth. Defaults to 0.0.
        dropout: Dropout rate applied after the GELU activation. Defaults to 0.0.
        expansion_factor: Expansion factor for the hidden dimension in the MLP.
            Defaults to 4.
    """

    def __init__(
        self,
        dim: int,
        drop_path: float = 0.0,
        dropout: float = 0.0,
        expansion_factor: int = 4,
    ) -> None:
        super().__init__()
        hidden_dim = dim * expansion_factor

        self.dwconv = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.pwconv2 = nn.Linear(hidden_dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Apply the ConvNeXt block to the input tensor.

        Args:
            x: Input tensor of shape ``(B, C, H, W)``.

        Returns:
            Output tensor of the same shape as the input.
        """
        residual = x

        # Depthwise convolution
        x = self.dwconv(x)

        # Channel-last for LayerNorm and linear layers
        x = x.permute(0, 2, 3, 1)  # (B, C, H, W) -> (B, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)  # (B, H, W, C) -> (B, C, H, W)

        # Stochastic depth + residual
        x = residual + self.drop_path(x)
        return x
