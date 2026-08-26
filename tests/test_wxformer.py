"""Tests for WxFormer V2 encoder-decoder."""

from __future__ import annotations

torch = __import__("pytest").importorskip("torch")

from planetary_imaging.nowcasting.wxformer import (
    DecoderBlock,
    PixelShuffleUpsampler,
    WxFormerBackbone,
    WxFormerDecoder,
)

# Small config for fast tests
SMALL_DIMS = (16, 32, 64, 128)
SMALL_BLOCKS = (1, 1, 1, 1)
SMALL_HEADS = (2, 4, 8, 16)


def test_pixel_shuffle_shape():
    """PixelShuffleUpsampler produces correct output shape."""
    module = PixelShuffleUpsampler(in_channels=64, out_channels=32, upscale=2)
    x = torch.randn(2, 64, 8, 8)
    out = module(x)
    assert out.shape == (2, 32, 16, 16)


def test_decoder_block_shape_with_skip():
    """DecoderBlock upsamples and fuses skip connection correctly."""
    block = DecoderBlock(in_channels=64, out_channels=32, skip_channels=32)
    x = torch.randn(2, 64, 8, 8)
    skip = torch.randn(2, 32, 16, 16)
    out = block(x, skip)
    assert out.shape == (2, 32, 16, 16)


def test_wxformer_decoder_full_shape():
    """WxFormerDecoder restores spatial resolution from bottleneck."""
    decoder = WxFormerDecoder(dims=SMALL_DIMS)
    bottleneck = torch.randn(2, 128, 2, 2)
    skips = [
        torch.randn(2, 16, 16, 16),  # stage 1 output
        torch.randn(2, 32, 8, 8),    # stage 2 output
        torch.randn(2, 64, 4, 4),    # stage 3 output
    ]
    out = decoder(bottleneck, skips)
    assert out.shape == (2, 16, 64, 64)


def test_wxformer_backbone_roundtrip():
    """WxFormerBackbone preserves spatial dimensions (B,6,64,64) -> (B,6,64,64)."""
    model = WxFormerBackbone(
        in_channels=6,
        out_channels=6,
        dims=SMALL_DIMS,
        blocks=SMALL_BLOCKS,
        heads=SMALL_HEADS,
    )
    x = torch.randn(2, 6, 64, 64)
    out = model(x)
    assert out.shape == (2, 6, 64, 64)


def test_gradient_flow():
    """Gradients flow from output back to input through the entire model."""
    model = WxFormerBackbone(
        in_channels=6,
        out_channels=6,
        dims=SMALL_DIMS,
        blocks=SMALL_BLOCKS,
        heads=SMALL_HEADS,
    )
    x = torch.randn(2, 6, 64, 64, requires_grad=True)
    out = model(x)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert torch.isfinite(x.grad).all()


def test_different_in_out_channels():
    """WxFormerBackbone handles different input and output channel counts."""
    model = WxFormerBackbone(
        in_channels=3,
        out_channels=12,
        dims=SMALL_DIMS,
        blocks=SMALL_BLOCKS,
        heads=SMALL_HEADS,
    )
    x = torch.randn(1, 3, 64, 64)
    out = model(x)
    assert out.shape == (1, 12, 64, 64)


def test_eval_deterministic():
    """Model produces identical outputs on repeated forward passes in eval mode."""
    model = WxFormerBackbone(
        in_channels=6,
        out_channels=6,
        dims=SMALL_DIMS,
        blocks=SMALL_BLOCKS,
        heads=SMALL_HEADS,
    )
    model.eval()
    x = torch.randn(1, 6, 64, 64)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.equal(out1, out2)
