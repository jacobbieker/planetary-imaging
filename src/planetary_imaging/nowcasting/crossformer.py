"""CrossFormer encoder backbone for multi-scale feature extraction.

Implements the CrossFormer architecture (arXiv:2608.20540) with cross-scale
embedding layers, short-distance attention, and long-distance attention for
hierarchical vision encoding in GOES-East nowcasting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

if TYPE_CHECKING:
    pass


@dataclass(frozen=True)
class CrossFormerConfig:
    """Configuration for the CrossFormer encoder.

    Attributes:
        in_channels: Number of input image channels.
        stage_dims: Hidden dimensions for each of the 4 stages.
        blocks_per_stage: Number of CrossFormerBlocks in each stage.
        heads_per_stage: Number of attention heads in each stage.
        group_size: Window size G for short-distance attention.
        lda_intervals: Sampling intervals for long-distance attention per stage.
        mlp_ratio: MLP hidden-dim expansion ratio.
        drop_path_rate: Maximum stochastic depth rate (linearly increases).
    """

    in_channels: int = 3
    stage_dims: tuple[int, ...] = (256, 512, 1024, 2048)
    blocks_per_stage: tuple[int, ...] = (2, 2, 18, 2)
    heads_per_stage: tuple[int, ...] = (8, 16, 32, 64)
    group_size: int = 7
    lda_intervals: tuple[int, ...] = (8, 4, 2, 1)
    mlp_ratio: float = 4.0
    drop_path_rate: float = 0.3


class DropPath(nn.Module):
    """Stochastic depth via dropping entire residual paths during training.

    Attributes:
        drop_prob: Probability of dropping the path.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        """Initialize DropPath.

        Args:
            drop_prob: Probability of dropping the path during training.
        """
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stochastic depth.

        Args:
            x: Input tensor of any shape.

        Returns:
            Tensor with same shape, randomly zeroed during training.
        """
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        return x / keep_prob * random_tensor


class CrossScaleEmbeddingLayer(nn.Module):
    """Cross-scale embedding layer (CEL) for multi-scale patch merging.

    Stage 1 uses 4 convolutional branches with kernels (4, 8, 16, 32) and
    stride 4. Later stages use 2 branches with kernels (2, 4) and stride 2.
    Outputs are concatenated and projected, followed by LayerNorm.

    Attributes:
        is_first: Whether this is the first stage embedding.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        is_first: bool = True,
    ) -> None:
        """Initialize CrossScaleEmbeddingLayer.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels after projection.
            is_first: If True, use stage-1 config (4 branches, stride 4).
                Otherwise use later-stage config (2 branches, stride 2).
        """
        super().__init__()
        self.is_first = is_first

        if is_first:
            kernels = [4, 8, 16, 32]
            stride = 4
        else:
            kernels = [2, 4]
            stride = 2

        self.branches = nn.ModuleList()
        for k in kernels:
            padding = (k - stride) // 2
            self.branches.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=k,
                    stride=stride,
                    padding=padding,
                )
            )

        self.projection = nn.Linear(out_channels * len(kernels), out_channels)
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply cross-scale embedding.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Tensor of shape (B, out_channels, H', W') where H' and W' are
            downsampled by stride 4 (stage 1) or stride 2 (later stages).
        """
        branch_outputs = [branch(x) for branch in self.branches]
        # All branches produce same spatial size due to padding calculation
        b, _, h, w = branch_outputs[0].shape
        # Concatenate along channel dim: (B, C*num_branches, H', W')
        concatenated = torch.cat(branch_outputs, dim=1)
        # Reshape to (B, H'*W', C*num_branches) for linear projection
        concatenated = concatenated.permute(0, 2, 3, 1).reshape(b, h * w, -1)
        projected = self.projection(concatenated)
        normed = self.norm(projected)
        # Reshape back to (B, C_out, H', W')
        return normed.reshape(b, h, w, -1).permute(0, 3, 1, 2).contiguous()


class ShortDistanceAttention(nn.Module):
    """Short-distance attention (SDA) within local G x G windows.

    Partitions the spatial dimensions into non-overlapping windows of size
    G x G, applies multi-head self-attention within each window, then
    un-partitions. Handles padding when dimensions are not divisible by G.

    Attributes:
        dim: Feature dimension.
        num_heads: Number of attention heads.
        group_size: Window size G.
    """

    def __init__(self, dim: int, num_heads: int, group_size: int = 7) -> None:
        """Initialize ShortDistanceAttention.

        Args:
            dim: Input and output feature dimension.
            num_heads: Number of attention heads.
            group_size: Size of the local attention window.
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.group_size = group_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply short-distance window attention.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Tensor of shape (B, C, H, W).
        """
        b, c, h, w = x.shape
        g = self.group_size

        # Pad if necessary
        pad_h = (g - h % g) % g
        pad_w = (g - w % g) % g
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        _, _, hp, wp = x.shape
        nh, nw = hp // g, wp // g

        # Reshape to windows: (B, C, nh, G, nw, G) -> (B*nh*nw, G*G, C)
        x = x.reshape(b, c, nh, g, nw, g)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(b * nh * nw, g * g, c)

        # Multi-head self-attention
        qkv = self.qkv(x).reshape(
            b * nh * nw, g * g, 3, self.num_heads, self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # Each: (B*nh*nw, heads, G*G, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b * nh * nw, g * g, c)

        out = self.proj(out)

        # Un-partition: (B*nh*nw, G*G, C) -> (B, C, hp, wp)
        out = out.reshape(b, nh, nw, g, g, c)
        out = out.permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)

        # Remove padding
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]

        return out.contiguous()


class LongDistanceAttention(nn.Module):
    """Long-distance attention (LDA) via interval-based token sampling.

    Samples every I-th token from the flattened spatial sequence, performs
    multi-head self-attention among sampled tokens, then scatters results
    back. Handles padding when the token count is not divisible by I.

    Attributes:
        dim: Feature dimension.
        num_heads: Number of attention heads.
        interval: Sampling interval I.
    """

    def __init__(self, dim: int, num_heads: int, interval: int = 8) -> None:
        """Initialize LongDistanceAttention.

        Args:
            dim: Input and output feature dimension.
            num_heads: Number of attention heads.
            interval: Sampling interval for long-distance token grouping.
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.interval = interval
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply long-distance interval-sampled attention.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Tensor of shape (B, C, H, W).
        """
        b, c, h, w = x.shape
        n = h * w
        interval = self.interval

        # Flatten spatial dims: (B, C, H, W) -> (B, N, C)
        x_flat = x.permute(0, 2, 3, 1).reshape(b, n, c)

        # Pad token sequence to be divisible by interval
        pad_n = (interval - n % interval) % interval
        if pad_n > 0:
            x_flat = F.pad(x_flat, (0, 0, 0, pad_n))

        n_padded = n + pad_n
        group_size = n_padded // interval

        # Reshape: (B, N_padded, C) -> (B, interval, group_size, C)
        x_grouped = x_flat.reshape(b, group_size, interval, c)
        x_grouped = x_grouped.transpose(1, 2).reshape(
            b * interval, group_size, c
        )

        # Multi-head self-attention within each group
        qkv = self.qkv(x_grouped).reshape(
            b * interval, group_size, 3, self.num_heads, self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b * interval, group_size, c)

        out = self.proj(out)

        # Scatter back: (B*interval, group_size, C) -> (B, N_padded, C)
        out = out.reshape(b, interval, group_size, c)
        out = out.transpose(1, 2).reshape(b, n_padded, c)

        # Remove padding tokens
        if pad_n > 0:
            out = out[:, :n, :]

        # Reshape back to spatial: (B, N, C) -> (B, C, H, W)
        return out.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()


class Mlp(nn.Module):
    """MLP block with GELU activation for transformer blocks.

    Attributes:
        fc1: First linear projection (expansion).
        act: GELU activation.
        fc2: Second linear projection (reduction).
    """

    def __init__(self, dim: int, mlp_ratio: float = 4.0) -> None:
        """Initialize MLP.

        Args:
            dim: Input and output feature dimension.
            mlp_ratio: Hidden dimension expansion factor.
        """
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply two-layer MLP with GELU.

        Args:
            x: Input tensor.

        Returns:
            Output tensor with same shape as input.
        """
        return self.fc2(self.act(self.fc1(x)))


class CrossFormerBlock(nn.Module):
    """Single CrossFormer transformer block with alternating attention.

    Applies LayerNorm -> SDA/LDA (alternating) -> DropPath -> residual,
    then LayerNorm -> MLP -> DropPath -> residual.

    Attributes:
        dim: Feature dimension.
        use_sda: Whether this block uses SDA (True) or LDA (False).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        group_size: int = 7,
        lda_interval: int = 8,
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.0,
        use_sda: bool = True,
    ) -> None:
        """Initialize CrossFormerBlock.

        Args:
            dim: Feature dimension.
            num_heads: Number of attention heads.
            group_size: Window size for SDA.
            lda_interval: Sampling interval for LDA.
            mlp_ratio: MLP expansion ratio.
            drop_path_rate: Drop path probability.
            use_sda: If True, use SDA; otherwise use LDA.
        """
        super().__init__()
        self.dim = dim
        self.use_sda = use_sda

        self.norm1 = nn.LayerNorm(dim)
        if use_sda:
            self.attn = ShortDistanceAttention(dim, num_heads, group_size)
        else:
            self.attn = LongDistanceAttention(dim, num_heads, lda_interval)

        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply one CrossFormer block.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Tensor of shape (B, C, H, W).
        """
        b, c, h, w = x.shape

        # Attention branch with pre-norm
        shortcut = x
        # LayerNorm expects (B, ..., C), so permute
        x_norm = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x_attn = self.attn(x_norm)
        x = shortcut + self.drop_path(x_attn)

        # MLP branch with pre-norm
        shortcut = x
        # Permute for LayerNorm: (B, C, H, W) -> (B, H, W, C)
        x_norm = self.norm2(x.permute(0, 2, 3, 1))
        x_mlp = self.mlp(x_norm)
        # Back to (B, C, H, W)
        x_mlp = x_mlp.permute(0, 3, 1, 2)
        x = shortcut + self.drop_path(x_mlp)

        return x


class CrossFormerStage(nn.Module):
    """One stage of the CrossFormer encoder.

    Consists of a CrossScaleEmbeddingLayer followed by a sequence of
    CrossFormerBlocks with alternating SDA and LDA attention.

    Attributes:
        cel: Cross-scale embedding layer.
        blocks: Sequence of CrossFormer blocks.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        num_heads: int,
        *,
        group_size: int = 7,
        lda_interval: int = 8,
        mlp_ratio: float = 4.0,
        drop_path_rates: list[float] | None = None,
        is_first: bool = True,
    ) -> None:
        """Initialize CrossFormerStage.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            num_blocks: Number of transformer blocks.
            num_heads: Number of attention heads.
            group_size: Window size for SDA.
            lda_interval: Sampling interval for LDA.
            mlp_ratio: MLP expansion ratio.
            drop_path_rates: Per-block drop path rates.
            is_first: Whether this is the first stage.
        """
        super().__init__()
        if drop_path_rates is None:
            drop_path_rates = [0.0] * num_blocks

        self.cel = CrossScaleEmbeddingLayer(
            in_channels, out_channels, is_first=is_first
        )

        blocks = []
        for i in range(num_blocks):
            blocks.append(
                CrossFormerBlock(
                    dim=out_channels,
                    num_heads=num_heads,
                    group_size=group_size,
                    lda_interval=lda_interval,
                    mlp_ratio=mlp_ratio,
                    drop_path_rate=drop_path_rates[i],
                    use_sda=(i % 2 == 0),
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply embedding then transformer blocks.

        Args:
            x: Input tensor of shape (B, C_in, H, W).

        Returns:
            Tensor of shape (B, C_out, H', W').
        """
        x = self.cel(x)
        x = self.blocks(x)
        return x


class CrossFormerEncoder(nn.Module):
    """CrossFormer encoder with 4 hierarchical stages.

    Produces multi-scale feature maps from an input image, suitable for
    downstream tasks like nowcasting.

    Attributes:
        config: CrossFormer configuration.
        stages: The 4 encoder stages.
    """

    def __init__(self, config: CrossFormerConfig | None = None) -> None:
        """Initialize CrossFormerEncoder.

        Args:
            config: Configuration dataclass. Uses defaults if None.
        """
        super().__init__()
        if config is None:
            config = CrossFormerConfig()
        self.config = config

        # Compute linearly increasing drop path rates across all blocks
        total_blocks = sum(config.blocks_per_stage)
        dpr = [
            x.item()
            for x in torch.linspace(0, config.drop_path_rate, total_blocks)
        ]

        self.stages = nn.ModuleList()
        block_idx = 0
        for i in range(4):
            in_ch = config.in_channels if i == 0 else config.stage_dims[i - 1]
            out_ch = config.stage_dims[i]
            num_blocks = config.blocks_per_stage[i]
            stage_dpr = dpr[block_idx : block_idx + num_blocks]
            block_idx += num_blocks

            self.stages.append(
                CrossFormerStage(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    num_blocks=num_blocks,
                    num_heads=config.heads_per_stage[i],
                    group_size=config.group_size,
                    lda_interval=config.lda_intervals[i],
                    mlp_ratio=config.mlp_ratio,
                    drop_path_rates=stage_dpr,
                    is_first=(i == 0),
                )
            )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Encode input through 4 stages, returning multi-scale features.

        Args:
            x: Input tensor of shape (B, in_channels, H, W).

        Returns:
            List of 4 feature tensors at progressively lower spatial
            resolutions and higher channel dimensions.
        """
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features
