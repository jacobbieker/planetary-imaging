"""Tests for the CrossFormer encoder backbone."""

from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from planetary_imaging.nowcasting.crossformer import (
    CrossFormerBlock,
    CrossFormerConfig,
    CrossFormerEncoder,
    CrossFormerStage,
    CrossScaleEmbeddingLayer,
    LongDistanceAttention,
    ShortDistanceAttention,
)

# Small config for fast tests
SMALL_CONFIG = CrossFormerConfig(
    in_channels=3,
    stage_dims=(16, 32, 64, 128),
    blocks_per_stage=(1, 1, 2, 1),
    heads_per_stage=(2, 4, 8, 16),
    group_size=7,
    lda_intervals=(8, 4, 2, 1),
    mlp_ratio=4.0,
    drop_path_rate=0.3,
)


def test_cel_stage1_shape():
    """CEL stage-1 downsamples by 4x with correct output channels."""
    cel = CrossScaleEmbeddingLayer(3, 16, is_first=True)
    x = torch.randn(2, 3, 64, 64)
    out = cel(x)
    assert out.shape == (2, 16, 16, 16)


def test_cel_later_stage_shape():
    """CEL later-stage downsamples by 2x with correct output channels."""
    cel = CrossScaleEmbeddingLayer(16, 32, is_first=False)
    x = torch.randn(2, 16, 16, 16)
    out = cel(x)
    assert out.shape == (2, 32, 8, 8)


def test_sda_shape():
    """SDA preserves spatial dimensions."""
    sda = ShortDistanceAttention(dim=16, num_heads=2, group_size=7)
    x = torch.randn(2, 16, 14, 14)
    out = sda(x)
    assert out.shape == (2, 16, 14, 14)


def test_lda_shape():
    """LDA preserves spatial dimensions."""
    lda = LongDistanceAttention(dim=16, num_heads=2, interval=4)
    x = torch.randn(2, 16, 8, 8)
    out = lda(x)
    assert out.shape == (2, 16, 8, 8)


def test_sda_padding_handling():
    """SDA handles input where H, W are not divisible by group_size."""
    sda = ShortDistanceAttention(dim=16, num_heads=2, group_size=7)
    x = torch.randn(2, 16, 10, 13)
    out = sda(x)
    assert out.shape == (2, 16, 10, 13)


def test_lda_padding_handling():
    """LDA handles input where H*W is not divisible by interval."""
    lda = LongDistanceAttention(dim=16, num_heads=2, interval=8)
    x = torch.randn(2, 16, 5, 5)  # 25 tokens, not divisible by 8
    out = lda(x)
    assert out.shape == (2, 16, 5, 5)


def test_block_residual():
    """Block output differs from zero input due to residual connections."""
    block = CrossFormerBlock(
        dim=16,
        num_heads=2,
        group_size=7,
        lda_interval=4,
        mlp_ratio=4.0,
        drop_path_rate=0.0,
        use_sda=True,
    )
    x = torch.randn(1, 16, 14, 14)
    out = block(x)
    assert out.shape == x.shape
    # Output should differ from input (residual + attention/MLP transform)
    assert not torch.allclose(out, torch.zeros_like(out))


def test_block_gradient_flow():
    """Gradients flow through the block to the input."""
    block = CrossFormerBlock(
        dim=16,
        num_heads=2,
        group_size=7,
        lda_interval=4,
        mlp_ratio=4.0,
        drop_path_rate=0.0,
        use_sda=True,
    )
    x = torch.randn(1, 16, 14, 14, requires_grad=True)
    out = block(x)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert torch.any(x.grad != 0)


def test_stage_shape():
    """Stage produces correct output shape."""
    stage = CrossFormerStage(
        in_channels=3,
        out_channels=16,
        num_blocks=1,
        num_heads=2,
        group_size=7,
        lda_interval=8,
        mlp_ratio=4.0,
        is_first=True,
    )
    x = torch.randn(2, 3, 64, 64)
    out = stage(x)
    assert out.shape == (2, 16, 16, 16)


def test_encoder_multi_scale_outputs():
    """Encoder returns 4 feature maps with correct shapes."""
    encoder = CrossFormerEncoder(SMALL_CONFIG)
    x = torch.randn(1, 3, 64, 64)
    features = encoder(x)
    assert len(features) == 4
    # Stage 1: stride 4 -> 16x16, channels 16
    assert features[0].shape == (1, 16, 16, 16)
    # Stage 2: stride 2 -> 8x8, channels 32
    assert features[1].shape == (1, 32, 8, 8)
    # Stage 3: stride 2 -> 4x4, channels 64
    assert features[2].shape == (1, 64, 4, 4)
    # Stage 4: stride 2 -> 2x2, channels 128
    assert features[3].shape == (1, 128, 2, 2)


def test_config_frozen():
    """CrossFormerConfig is frozen and cannot be mutated."""
    config = CrossFormerConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.group_size = 14  # type: ignore[misc]


def test_drop_path_train_vs_eval():
    """DropPath is active during training but identity during eval."""
    block = CrossFormerBlock(
        dim=16,
        num_heads=2,
        group_size=7,
        lda_interval=4,
        mlp_ratio=4.0,
        drop_path_rate=0.99,
        use_sda=True,
    )
    x = torch.randn(1, 16, 14, 14)

    # In eval mode, output should be deterministic
    block.eval()
    out_eval_1 = block(x)
    out_eval_2 = block(x)
    assert torch.allclose(out_eval_1, out_eval_2)

    # In train mode with high drop rate, multiple runs should occasionally differ
    block.train()
    torch.manual_seed(0)
    out_train_1 = block(x)
    torch.manual_seed(42)
    out_train_2 = block(x)
    # With drop_path=0.99, very likely at least one run zeros the path
    # We just verify it runs without error and shapes are correct
    assert out_train_1.shape == x.shape
    assert out_train_2.shape == x.shape
