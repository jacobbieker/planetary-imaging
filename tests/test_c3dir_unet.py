"""Tests for C3DIR ConvNeXt blocks and Asymmetric U-Net."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def test_convnext_block_preserves_shape():
    """ConvNeXt block preserves spatial and channel dimensions."""
    from planetary_imaging.c3dir.convnext import ConvNeXtBlock

    block = ConvNeXtBlock(dim=32, kernel_size=5)
    x = torch.randn(2, 32, 16, 16)
    out = block(x)
    assert out.shape == (2, 32, 16, 16)


def test_convnext_residual_nonzero():
    """ConvNeXt block output differs from zero (residual adds something)."""
    from planetary_imaging.c3dir.convnext import ConvNeXtBlock

    block = ConvNeXtBlock(dim=32, kernel_size=5)
    block.eval()
    x = torch.randn(2, 32, 16, 16)
    out = block(x)
    assert not torch.allclose(out, torch.zeros_like(out))


def test_droppath_p1_zeros():
    """DropPath with p=1.0 in train mode produces all zeros."""
    from planetary_imaging.c3dir.convnext import DropPath

    dp = DropPath(p=1.0)
    dp.train()
    x = torch.randn(4, 8, 4, 4)
    out = dp(x)
    assert torch.allclose(out, torch.zeros_like(out))


def test_droppath_p0_identity():
    """DropPath with p=0.0 returns the input unchanged."""
    from planetary_imaging.c3dir.convnext import DropPath

    dp = DropPath(p=0.0)
    dp.train()
    x = torch.randn(4, 8, 4, 4)
    out = dp(x)
    assert torch.equal(out, x)


def test_encoder_level_shape():
    """Encoder level with pooling halves spatial dims and projects channels."""
    from planetary_imaging.c3dir.unet import EncoderLevel

    enc = EncoderLevel(in_dim=64, out_dim=128, num_blocks=2, first_level=False)
    x = torch.randn(2, 64, 32, 32)
    out = enc(x)
    assert out.shape == (2, 128, 16, 16)


def test_decoder_level_with_skip():
    """Decoder level upsamples and fuses with skip to produce correct shape."""
    from planetary_imaging.c3dir.unet import DecoderLevel

    dec = DecoderLevel(in_dim=256, skip_dim=128, out_dim=256)
    x = torch.randn(2, 256, 8, 8)
    skip = torch.randn(2, 128, 16, 16)
    out = dec(x, skip)
    assert out.shape == (2, 256, 16, 16)


def test_full_unet_preserves_spatial():
    """Full Asymmetric U-Net preserves spatial dimensions."""
    from planetary_imaging.c3dir.unet import AsymmetricUNet

    model = AsymmetricUNet(in_channels=16, encoder_dims=(64, 128, 256), decoder_dim=256)
    x = torch.randn(2, 16, 64, 64)
    out = model(x)
    assert out.shape == (2, 256, 64, 64)


def test_gradient_flow():
    """All parameters receive gradients after a backward pass."""
    from planetary_imaging.c3dir.unet import AsymmetricUNet

    model = AsymmetricUNet(in_channels=16, encoder_dims=(64, 128, 256), decoder_dim=256)
    x = torch.randn(2, 16, 64, 64)
    out = model(x)
    loss = out.sum()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"


def test_eval_deterministic():
    """In eval mode, the same input produces the same output twice."""
    from planetary_imaging.c3dir.unet import AsymmetricUNet

    model = AsymmetricUNet(in_channels=16, encoder_dims=(64, 128, 256), decoder_dim=256)
    model.eval()
    x = torch.randn(2, 16, 64, 64)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.equal(out1, out2)
