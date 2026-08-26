"""WxFormer V2 encoder-decoder for GOES-East nowcasting.

Self-contained implementation with simplified encoder stages based on
the architecture described in arXiv:2608.20540.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812


class PixelShuffleUpsampler(nn.Module):
    """Upsamples spatial resolution using sub-pixel convolution.

    Applies Conv2d to expand channels, PixelShuffle to rearrange into
    spatial dimensions, then a refinement convolution with GroupNorm and SiLU.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels after upsampling.
        upscale: Spatial upscale factor.
    """

    def __init__(self, in_channels: int, out_channels: int, upscale: int = 2) -> None:
        super().__init__()
        self.expand = nn.Conv2d(in_channels, out_channels * upscale**2, kernel_size=1)
        self.shuffle = nn.PixelShuffle(upscale)
        self.refine = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``.

        Returns:
            Upsampled tensor of shape ``(B, C_out, H*upscale, W*upscale)``.
        """
        x = self.shuffle(self.expand(x))
        return self.act(self.norm(self.refine(x)))


class TransformerBlock(nn.Module):
    """Simple transformer block with multi-head self-attention and MLP.

    Operates on spatial feature maps by reshaping to token sequences
    for attention computation.

    Args:
        dim: Feature dimension (channel count).
        heads: Number of attention heads.
        mlp_ratio: MLP hidden dimension multiplier.
    """

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(B, C, H, W)``.

        Returns:
            Output tensor of shape ``(B, C, H, W)``.
        """
        b, c, h, w = x.shape
        # Reshape to token sequence: (B, H*W, C)
        tokens = x.permute(0, 2, 3, 1).reshape(b, h * w, c)

        # Self-attention with residual
        normed = self.norm1(tokens)
        attn_out, _ = self.attn(normed, normed, normed)
        tokens = tokens + attn_out

        # MLP with residual
        tokens = tokens + self.mlp(self.norm2(tokens))

        # Reshape back to spatial: (B, C, H, W)
        return tokens.reshape(b, h, w, c).permute(0, 3, 1, 2)


class EncoderStage(nn.Module):
    """Simplified encoder stage with patch embedding and transformer blocks.

    Applies strided convolution for spatial downsampling, followed by
    LayerNorm and a sequence of TransformerBlocks.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        stride: Downsampling stride (also used as kernel size).
        num_blocks: Number of transformer blocks.
        heads: Number of attention heads per block.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        num_blocks: int,
        heads: int,
    ) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(
            in_channels, out_channels, kernel_size=stride, stride=stride
        )
        self.norm = nn.LayerNorm(out_channels)
        self.blocks = nn.ModuleList(
            [TransformerBlock(out_channels, heads) for _ in range(num_blocks)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``.

        Returns:
            Downsampled tensor of shape ``(B, C_out, H//stride, W//stride)``.
        """
        x = self.patch_embed(x)
        # Apply LayerNorm in channel dimension
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        x = self.norm(x)
        x = x.reshape(b, h, w, c).permute(0, 3, 1, 2)

        for block in self.blocks:
            x = block(x)
        return x


class DecoderBlock(nn.Module):
    """Decoder block that upsamples and fuses with an encoder skip connection.

    Upsamples the input using either transposed convolution or
    PixelShuffleUpsampler, concatenates the skip connection, and
    applies two Conv2d-GroupNorm-SiLU layers for refinement.

    Args:
        in_channels: Number of input channels from the deeper decoder level.
        out_channels: Number of output channels.
        skip_channels: Number of channels in the skip connection.
        use_pixel_shuffle: If True, use PixelShuffleUpsampler instead of
            ConvTranspose2d for upsampling.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        skip_channels: int,
        use_pixel_shuffle: bool = False,
    ) -> None:
        super().__init__()
        if use_pixel_shuffle:
            self.upsample: nn.Module = PixelShuffleUpsampler(in_channels, out_channels, upscale=2)
        else:
            self.upsample = nn.ConvTranspose2d(
                in_channels, out_channels, kernel_size=2, stride=2
            )

        fuse_in = out_channels + skip_channels
        self.conv1 = nn.Conv2d(fuse_in, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(
            num_groups=min(8, out_channels), num_channels=out_channels
        )
        self.act1 = nn.SiLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(
            num_groups=min(8, out_channels), num_channels=out_channels
        )
        self.act2 = nn.SiLU()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor from deeper decoder level, shape ``(B, C_in, H, W)``.
            skip: Skip connection tensor from encoder, shape ``(B, C_skip, 2H, 2W)``.

        Returns:
            Fused tensor of shape ``(B, C_out, 2H, 2W)``.
        """
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.act1(self.norm1(self.conv1(x)))
        return self.act2(self.norm2(self.conv2(x)))


class WxFormerDecoder(nn.Module):
    """Decoder with skip connections that restores the original spatial resolution.

    Uses 3 DecoderBlocks to upsample from the bottleneck back to the
    first encoder stage resolution (8x upsample), then 2 consecutive
    PixelShuffleUpsamplers for the final 4x upsample (matching the
    first encoder stage's 4x downsample).

    Args:
        dims: Tuple of channel dimensions for each encoder stage,
            ordered from shallowest to deepest (e.g., ``(16, 32, 64, 128)``).
    """

    def __init__(self, dims: tuple[int, ...]) -> None:
        super().__init__()
        if len(dims) != 4:
            msg = f"Expected 4 encoder stage dimensions, got {len(dims)}"
            raise ValueError(msg)

        # 3 decoder blocks: stage4->stage3, stage3->stage2, stage2->stage1
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(
                in_channels=dims[3], out_channels=dims[2], skip_channels=dims[2]
            ),
            DecoderBlock(
                in_channels=dims[2], out_channels=dims[1], skip_channels=dims[1]
            ),
            DecoderBlock(
                in_channels=dims[1], out_channels=dims[0], skip_channels=dims[0]
            ),
        ])

        # Final 4x upsample via 2 consecutive 2x PixelShuffleUpsamplers
        self.final_upsample = nn.Sequential(
            PixelShuffleUpsampler(dims[0], dims[0], upscale=2),
            PixelShuffleUpsampler(dims[0], dims[0], upscale=2),
        )

    def forward(
        self,
        bottleneck: torch.Tensor,
        skips: list[torch.Tensor],
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            bottleneck: Deepest encoder output, shape ``(B, dims[3], H, W)``.
            skips: Skip connections from encoder stages 1-3 (shallowest to
                deepest), as a list of 3 tensors.

        Returns:
            Decoded tensor at original resolution, shape ``(B, dims[0], H_orig, W_orig)``.
        """
        x = bottleneck
        # Skips are [stage1, stage2, stage3]; decoder goes deep-to-shallow
        for i, block in enumerate(self.decoder_blocks):
            skip_idx = len(skips) - 1 - i
            x = block(x, skips[skip_idx])

        return self.final_upsample(x)


class WxFormerBackbone(nn.Module):
    """WxFormer V2 backbone with encoder and decoder.

    Self-contained encoder-decoder architecture with 4 encoder stages
    (total 32x downsampling) and a decoder that restores the original
    spatial resolution.

    Input height and width must be divisible by 32. If not, the input
    is automatically padded and the output is cropped to match.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        dims: Channel dimensions for each encoder stage. Defaults to
            ``(64, 128, 256, 512)``.
        blocks: Number of transformer blocks per encoder stage. Defaults to
            ``(2, 2, 6, 2)``.
        heads: Number of attention heads per encoder stage. Defaults to
            ``(2, 4, 8, 16)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dims: tuple[int, ...] = (64, 128, 256, 512),
        blocks: tuple[int, ...] = (2, 2, 6, 2),
        heads: tuple[int, ...] = (2, 4, 8, 16),
    ) -> None:
        super().__init__()
        if len(dims) != 4 or len(blocks) != 4 or len(heads) != 4:
            msg = "dims, blocks, and heads must each have exactly 4 elements"
            raise ValueError(msg)

        strides = (4, 2, 2, 2)
        stage_in_channels = [in_channels, dims[0], dims[1], dims[2]]

        self.encoder_stages = nn.ModuleList([
            EncoderStage(stage_in_channels[i], dims[i], strides[i], blocks[i], heads[i])
            for i in range(4)
        ])

        self.decoder = WxFormerDecoder(dims)
        self.output_proj = nn.Conv2d(dims[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(B, C_in, H, W)``.

        Returns:
            Output tensor of shape ``(B, C_out, H, W)``.
        """
        _, _, h, w = x.shape

        # Pad to multiple of 32 if needed
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        # Encoder
        skips: list[torch.Tensor] = []
        for i, stage in enumerate(self.encoder_stages):
            x = stage(x)
            if i < 3:
                skips.append(x)

        # Decoder
        x = self.decoder(x, skips)

        # Output projection
        x = self.output_proj(x)

        # Crop to original size
        if pad_h > 0 or pad_w > 0:
            x = x[:, :, :h, :w]

        return x
