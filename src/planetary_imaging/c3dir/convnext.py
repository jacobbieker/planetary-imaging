"""ConvNeXt building blocks for C3DIR.

Implements DropPath (stochastic depth) and a ConvNeXt block following the
architecture described in arXiv:2607.16929.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DropPath(nn.Module):
    """Stochastic depth via drop-path regularisation.

    During training, entire residual branches are dropped with probability *p*.
    During evaluation the module acts as an identity.

    Args:
        p: Drop probability in [0, 1].
    """

    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stochastic depth.

        Args:
            x: Input tensor of arbitrary shape (leading dimension is batch).

        Returns:
            The (possibly dropped) tensor, scaled by 1/(1-p) during training.
        """
        if not self.training or self.p == 0.0:
            return x
        if self.p == 1.0:
            return torch.zeros_like(x)
        keep_prob = 1.0 - self.p
        # Shape: (B, 1, 1, ...) to broadcast over spatial / channel dims.
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(torch.full(shape, keep_prob, device=x.device, dtype=x.dtype))
        return x * mask / keep_prob


class ConvNeXtBlock(nn.Module):
    """Single ConvNeXt v2-style block.

    Sequence:
        depthwise Conv2d -> LayerNorm (channel-last) -> Linear (expand)
        -> GELU -> Dropout -> Linear (project) -> DropPath -> + residual

    Args:
        dim: Number of input/output channels.
        kernel_size: Spatial kernel size for the depthwise convolution.
        expansion: Channel expansion ratio for the inverted bottleneck.
        dropout: Dropout probability after the GELU activation.
        drop_path: DropPath (stochastic depth) probability.
    """

    def __init__(
        self,
        dim: int,
        kernel_size: int = 5,
        expansion: int = 4,
        dropout: float = 0.125,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = dim * expansion

        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim,
        )
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.pwconv2 = nn.Linear(hidden_dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection.

        Args:
            x: Input tensor of shape ``(B, C, H, W)``.

        Returns:
            Output tensor of the same shape.
        """
        residual = x

        # Depthwise convolution
        out = self.dwconv(x)

        # Channel-last LayerNorm: (B,C,H,W) -> (B,H,W,C) -> LN -> (B,C,H,W)
        out = out.permute(0, 2, 3, 1)
        out = self.norm(out)

        # Inverted bottleneck MLP
        out = self.pwconv1(out)
        out = self.act(out)
        out = self.dropout(out)
        out = self.pwconv2(out)

        # Back to channels-first
        out = out.permute(0, 3, 1, 2)

        out = self.drop_path(out)
        return out + residual
