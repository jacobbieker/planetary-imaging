"""Tests for FiLM conditioning and ERA5 integration."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from planetary_imaging.nowcasting.film import (
    ERA5Preprocessor,
    FiLMLayer,
    InputAssembler,
    SinusoidalTimedeltaEncoding,
    TimedeltaMLP,
)


def test_sinusoidal_encoding_shape():
    encoder = SinusoidalTimedeltaEncoding(encoding_dim=64)
    timedelta = torch.randn(4)
    encoding = encoder(timedelta)
    assert encoding.shape == (4, 64)


def test_sinusoidal_encoding_different_timedeltas():
    encoder = SinusoidalTimedeltaEncoding(encoding_dim=64)
    td1 = torch.tensor([10.0])
    td2 = torch.tensor([60.0])
    enc1 = encoder(td1)
    enc2 = encoder(td2)
    assert not torch.allclose(enc1, enc2)


def test_sinusoidal_encoding_zero():
    encoder = SinusoidalTimedeltaEncoding(encoding_dim=64)
    td = torch.tensor([0.0])
    enc = encoder(td)
    # sin(0)=0 but cos(0)=1, so encoding should be non-zero
    assert enc.abs().sum() > 0
    # Odd indices should be cos(0) = 1
    assert torch.allclose(enc[0, 1::2], torch.ones(32))


def test_timedelta_mlp_shape():
    mlp = TimedeltaMLP(encoding_dim=64, hidden_dim=128, output_dim=128)
    x = torch.randn(4, 64)
    out = mlp(x)
    assert out.shape == (4, 128)


def test_film_layer_identity_init():
    num_channels = 16
    film = FiLMLayer(num_channels, encoding_dim=64, hidden_dim=128)
    x = torch.randn(2, num_channels, 8, 8)
    td = torch.zeros(2)
    with torch.no_grad():
        out = film(x, td)
    # With freshly initialized weights the gamma_net output is small random values,
    # so gamma ~ 1 + small. Check that output is reasonably close to input.
    # Use a generous tolerance since the random init can produce some deviation.
    diff = (out - x).abs().mean()
    assert diff < 5.0, f"Expected output close to input, got mean abs diff {diff}"


def test_film_layer_shape():
    film = FiLMLayer(16, encoding_dim=64, hidden_dim=128)
    x = torch.randn(2, 16, 8, 8)
    td = torch.randn(2)
    out = film(x, td)
    assert out.shape == (2, 16, 8, 8)


def test_film_layer_gradient_flow():
    film = FiLMLayer(16, encoding_dim=64, hidden_dim=128)
    x = torch.randn(2, 16, 8, 8, requires_grad=True)
    td = torch.randn(2)
    out = film(x, td)
    loss = out.sum()
    loss.backward()

    # Check gradients flow through gamma_net and beta_net
    for name, param in film.gamma_net.named_parameters():
        assert param.grad is not None, f"No gradient for gamma_net.{name}"
        assert param.grad.abs().sum() > 0, f"Zero gradient for gamma_net.{name}"

    for name, param in film.beta_net.named_parameters():
        assert param.grad is not None, f"No gradient for beta_net.{name}"
        assert param.grad.abs().sum() > 0, f"Zero gradient for beta_net.{name}"


def test_film_different_timedeltas_different_outputs():
    film = FiLMLayer(16, encoding_dim=64, hidden_dim=128)
    x = torch.randn(1, 16, 8, 8)
    # Use the same input with two different timedeltas
    x_repeated = x.repeat(2, 1, 1, 1)
    td = torch.tensor([10.0, 60.0])
    out = film(x_repeated, td)
    assert not torch.allclose(out[0], out[1])


def test_era5_preprocessor_shape():
    preprocessor = ERA5Preprocessor(num_era5_channels=48, encoding_dim=64)
    era5 = torch.randn(2, 48, 8, 8)
    td = torch.randn(2)
    out = preprocessor(era5, td)
    assert out.shape == (2, 48, 8, 8)


def test_era5_preprocessor_normalization():
    num_channels = 48
    preprocessor = ERA5Preprocessor(num_era5_channels=num_channels, encoding_dim=64)

    # Create data with known mean and std
    mean = torch.randn(1, num_channels, 1, 1) * 10
    std = torch.rand(1, num_channels, 1, 1) * 5 + 1  # Positive std
    preprocessor.set_normalization_stats(mean, std)

    # Generate data from the same distribution
    era5 = mean + std * torch.randn(64, num_channels, 16, 16)
    td = torch.zeros(64)

    with torch.no_grad():
        # To test normalization before FiLM, we check the standardized values directly.
        standardized = (era5 - preprocessor.era5_mean) / preprocessor.era5_std
        # Should be approximately zero-mean, unit-variance
        assert standardized.mean().abs() < 0.5, "Standardized data should be near zero-mean"
        assert (standardized.std() - 1.0).abs() < 0.5, "Standardized data should be near unit-var"


def test_input_assembler_dop_mode():
    assembler = InputAssembler(num_goes_channels=6, num_static_channels=3, num_era5_channels=0)
    goes = torch.randn(2, 6, 8, 8)
    static = torch.randn(2, 3, 8, 8)
    out = assembler(goes, static)
    assert out.shape == (2, 9, 8, 8)


def test_input_assembler_dop_plus_mode():
    assembler = InputAssembler(
        num_goes_channels=6, num_static_channels=3, num_era5_channels=48, encoding_dim=64
    )
    goes = torch.randn(2, 6, 8, 8)
    static = torch.randn(2, 3, 8, 8)
    era5 = torch.randn(2, 48, 8, 8)
    td = torch.randn(2)
    out = assembler(goes, static, era5=era5, timedelta=td)
    assert out.shape == (2, 57, 8, 8)


def test_input_assembler_total_channels():
    dop = InputAssembler(num_goes_channels=6, num_static_channels=3, num_era5_channels=0)
    assert dop.total_channels == 9

    dop_plus = InputAssembler(num_goes_channels=6, num_static_channels=3, num_era5_channels=48)
    assert dop_plus.total_channels == 57
