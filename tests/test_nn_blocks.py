"""Tests for shared neural network building blocks."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from planetary_imaging.nn.blocks import ConvNeXtBlock, DropPath  # noqa: E402


class TestDropPath:
    """Tests for the DropPath module."""

    def test_identity_when_prob_zero(self) -> None:
        """DropPath with p=0 acts as identity."""
        dp = DropPath(drop_prob=0.0)
        dp.train()
        x = torch.randn(4, 3, 8, 8)
        out = dp(x)
        assert torch.equal(out, x)

    def test_zeros_when_prob_one(self) -> None:
        """DropPath with p=1 returns zeros."""
        dp = DropPath(drop_prob=1.0)
        dp.train()
        x = torch.randn(4, 3, 8, 8)
        out = dp(x)
        assert torch.equal(out, torch.zeros_like(x))

    def test_preserves_shape(self) -> None:
        """DropPath preserves the input shape."""
        dp = DropPath(drop_prob=0.5)
        dp.train()
        x = torch.randn(4, 3, 8, 8)
        out = dp(x)
        assert out.shape == x.shape

    def test_disabled_in_eval_mode(self) -> None:
        """DropPath in eval mode returns input unchanged."""
        dp = DropPath(drop_prob=0.9)
        dp.eval()
        x = torch.randn(4, 3, 8, 8)
        out = dp(x)
        assert torch.equal(out, x)


class TestConvNeXtBlock:
    """Tests for the ConvNeXtBlock module."""

    def test_preserves_spatial_shape(self) -> None:
        """ConvNeXtBlock preserves the spatial dimensions."""
        block = ConvNeXtBlock(dim=32)
        x = torch.randn(2, 32, 16, 16)
        out = block(x)
        assert out.shape == x.shape

    def test_residual_connection(self) -> None:
        """ConvNeXtBlock output is non-zero for non-zero input (residual works)."""
        block = ConvNeXtBlock(dim=32)
        block.eval()
        x = torch.ones(2, 32, 8, 8)
        out = block(x)
        assert not torch.equal(out, torch.zeros_like(out))

    def test_gradient_flow(self) -> None:
        """Gradients flow through the ConvNeXtBlock."""
        block = ConvNeXtBlock(dim=16)
        x = torch.randn(2, 16, 8, 8, requires_grad=True)
        out = block(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert not torch.all(x.grad == 0)

    @pytest.mark.parametrize("dim", [16, 32, 64])
    def test_different_dims(self, dim: int) -> None:
        """ConvNeXtBlock works with different channel dimensions."""
        block = ConvNeXtBlock(dim=dim)
        x = torch.randn(2, dim, 8, 8)
        out = block(x)
        assert out.shape == (2, dim, 8, 8)
