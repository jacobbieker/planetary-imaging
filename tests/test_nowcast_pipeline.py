"""Tests for the GOES-East nowcasting model and pipeline."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
xr = pytest.importorskip("xarray")

from planetary_imaging.nowcasting.model import GOESNowcaster
from planetary_imaging.nowcasting.pipeline import NowcastPipeline


# ---------------------------------------------------------------------------
# Model forward pass tests
# ---------------------------------------------------------------------------


def test_forward_dop_shape():
    """DOP forward pass produces (B, 6, H, W) from (B, 9, H, W)."""
    model = GOESNowcaster(in_channels=9)
    x = torch.randn(2, 9, 64, 64)
    out = model(x)
    assert out.shape == (2, 6, 64, 64)


def test_forward_dop_plus_shape():
    """DOP+ forward pass produces (B, 6, H, W) from (B, 57, H, W)."""
    model = GOESNowcaster(in_channels=57)
    x = torch.randn(2, 57, 64, 64)
    out = model(x)
    assert out.shape == (2, 6, 64, 64)


def test_gradient_flow():
    """Gradients flow from output back through all encoder/decoder parameters."""
    model = GOESNowcaster(in_channels=9)
    x = torch.randn(1, 9, 32, 32, requires_grad=True)
    out = model(x)
    loss = out.sum()
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"
        assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"


# ---------------------------------------------------------------------------
# Autoregressive sequence tests
# ---------------------------------------------------------------------------


def test_predict_sequence_returns_n_steps():
    """predict_sequence returns a list of length n_steps."""
    model = GOESNowcaster(in_channels=9)
    goes = torch.randn(1, 6, 32, 32)
    static = torch.randn(1, 3, 32, 32)
    preds = model.predict_sequence(goes, static, n_steps=4, variant="dop")
    assert len(preds) == 4


def test_predict_sequence_shapes():
    """Each prediction in the sequence has the correct shape."""
    model = GOESNowcaster(in_channels=9)
    goes = torch.randn(1, 6, 32, 32)
    static = torch.randn(1, 3, 32, 32)
    preds = model.predict_sequence(goes, static, n_steps=3, variant="dop")
    for pred in preds:
        assert pred.shape == (1, 6, 32, 32)


def test_autoregressive_outputs_differ():
    """Successive autoregressive steps produce different outputs."""
    model = GOESNowcaster(in_channels=9)
    goes = torch.randn(1, 6, 32, 32)
    static = torch.randn(1, 3, 32, 32)
    preds = model.predict_sequence(goes, static, n_steps=3, variant="dop")
    # At least one pair of consecutive steps should differ
    any_different = any(
        not torch.allclose(preds[i], preds[i + 1]) for i in range(len(preds) - 1)
    )
    assert any_different, "All autoregressive steps produced identical output"


# ---------------------------------------------------------------------------
# Pipeline tests
# ---------------------------------------------------------------------------


def test_pipeline_dataset_structure():
    """Pipeline.forecast returns an xr.Dataset with expected dims and vars."""
    model = GOESNowcaster(in_channels=9)
    model.eval()
    pipeline = NowcastPipeline(model, device="cpu")

    goes = torch.randn(1, 6, 32, 32)
    static = torch.randn(1, 3, 32, 32)
    ds = pipeline.forecast(goes, static, lead_hours=4)

    assert isinstance(ds, xr.Dataset)
    assert "forecast" in ds.data_vars
    assert set(ds.dims) == {"time", "channel", "lat", "lon"}
    assert ds.sizes["time"] == 4
    assert ds.sizes["channel"] == 6


def test_pipeline_lead_times():
    """Lead time coordinate values match the requested number of hours."""
    model = GOESNowcaster(in_channels=9)
    model.eval()
    pipeline = NowcastPipeline(model, device="cpu")

    goes = torch.randn(1, 6, 32, 32)
    static = torch.randn(1, 3, 32, 32)
    ds = pipeline.forecast(goes, static, lead_hours=6)

    lead_times = ds.coords["lead_time"].values
    assert len(lead_times) == 6


def test_assemble_dop_channels():
    """_assemble_input produces 9 channels for the DOP variant."""
    model = GOESNowcaster(in_channels=9)
    pipeline = NowcastPipeline(model, device="cpu")

    goes = torch.randn(1, 6, 32, 32)
    static = torch.randn(1, 3, 32, 32)
    assembled = pipeline._assemble_input(goes, static)
    assert assembled.shape[1] == 9


def test_assemble_dop_plus_channels():
    """_assemble_input produces 57 channels for the DOP+ variant."""
    model = GOESNowcaster(in_channels=57)
    pipeline = NowcastPipeline(model, device="cpu")

    goes = torch.randn(1, 6, 32, 32)
    static = torch.randn(1, 3, 32, 32)
    era5 = torch.randn(1, 48, 32, 32)
    assembled = pipeline._assemble_input(goes, static, era5=era5)
    assert assembled.shape[1] == 57


def test_eval_deterministic():
    """Model in eval mode produces identical outputs for the same input."""
    model = GOESNowcaster(in_channels=9)
    model.eval()
    x = torch.randn(1, 9, 32, 32)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.allclose(out1, out2), "Eval mode should be deterministic"
