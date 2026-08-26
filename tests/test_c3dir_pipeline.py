"""Tests for the C3DIR model and inference pipeline."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
xr = pytest.importorskip("xarray")

from planetary_imaging.c3dir.model import C3DIR
from planetary_imaging.c3dir.pipeline import C3DIRPipeline


# -- Model forward shape tests --


def test_forward_output_shapes():
    """C3DIR forward returns correct shapes for masks, water_content, and radii."""
    model = C3DIR(in_channels=16)
    x = torch.randn(2, 16, 64, 64)
    out = model(x)
    assert out["masks"].shape == (2, 4, 80, 64, 64)
    assert out["water_content"].shape == (2, 3, 80, 64, 64)
    assert out["effective_radii"].shape == (2, 2, 80, 64, 64)


def test_forward_different_input_channels():
    """C3DIR forward works with a different number of input channels."""
    model = C3DIR(in_channels=8)
    x = torch.randn(1, 8, 32, 32)
    out = model(x)
    assert out["masks"].shape == (1, 4, 80, 32, 32)
    assert out["water_content"].shape == (1, 3, 80, 32, 32)
    assert out["effective_radii"].shape == (1, 2, 80, 32, 32)


def test_forward_masks_are_raw_logits():
    """Forward pass masks are raw logits that can be negative."""
    model = C3DIR(in_channels=4)
    x = torch.randn(2, 4, 16, 16)
    out = model(x)
    # Raw logits should have both positive and negative values (statistically)
    assert out["masks"].min().item() < 0.0 or out["masks"].max().item() > 1.0


# -- Predict post-processing tests --


def test_predict_masks_in_zero_one():
    """Predict masks are in [0, 1] after sigmoid."""
    model = C3DIR(in_channels=4)
    x = torch.randn(2, 4, 16, 16)
    out = model.predict(x)
    assert out["masks"].min().item() >= 0.0
    assert out["masks"].max().item() <= 1.0


def test_predict_water_content_non_negative():
    """Predict water content is non-negative after inverse log scale."""
    model = C3DIR(in_channels=4)
    x = torch.randn(2, 4, 16, 16)
    out = model.predict(x)
    assert out["water_content"].min().item() >= 0.0


def test_predict_radii_clipped():
    """Predict effective radii are clipped to valid ranges."""
    model = C3DIR(in_channels=4)
    x = torch.randn(2, 4, 16, 16)
    out = model.predict(x)
    ice_radii = out["effective_radii"][:, 0]
    liquid_radii = out["effective_radii"][:, 1]
    assert ice_radii.min().item() >= 0.0
    assert ice_radii.max().item() <= 140.0
    assert liquid_radii.min().item() >= 0.0
    assert liquid_radii.max().item() <= 35.0


# -- Column integration tests --


def test_column_integrate_shape():
    """Column integration reduces vertical dimension: (B,3,80,H,W) -> (B,3,H,W)."""
    wc = torch.randn(2, 3, 80, 16, 16)
    wp = C3DIR.column_integrate(wc)
    assert wp.shape == (2, 3, 16, 16)


def test_column_integrate_zeros():
    """Column integration of all-zero water content yields zero water paths."""
    wc = torch.zeros(2, 3, 80, 8, 8)
    wp = C3DIR.column_integrate(wc)
    assert torch.all(wp == 0.0)


# -- Gradient flow test --


def test_gradient_flow():
    """Gradients flow through the full model without NaN."""
    model = C3DIR(in_channels=4)
    x = torch.randn(1, 4, 16, 16, requires_grad=True)
    out = model(x)
    loss = out["masks"].sum() + out["water_content"].sum() + out["effective_radii"].sum()
    loss.backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()


# -- Pipeline tests --


def test_pipeline_retrieve_returns_dataset():
    """Pipeline retrieve returns an xr.Dataset with the correct variables."""
    model = C3DIR(in_channels=4)
    pipeline = C3DIRPipeline(model, device="cpu")
    imager = torch.randn(4, 32, 32)
    ds = pipeline.retrieve(imager)
    assert isinstance(ds, xr.Dataset)
    expected_vars = {
        "ice_water_content",
        "liquid_water_content",
        "rain_water_content",
        "ice_mask",
        "liquid_mask",
        "rain_mask",
        "any_hydrometeor_mask",
        "ice_effective_radius",
        "liquid_effective_radius",
        "ice_water_path",
        "liquid_water_path",
        "rain_water_path",
    }
    assert expected_vars.issubset(set(ds.data_vars))


def test_pipeline_altitude_coordinate():
    """Pipeline dataset has an altitude coordinate with 80 levels."""
    model = C3DIR(in_channels=4)
    pipeline = C3DIRPipeline(model, device="cpu")
    imager = torch.randn(4, 16, 16)
    ds = pipeline.retrieve(imager)
    assert "altitude" in ds.coords
    assert len(ds.coords["altitude"]) == 80


def test_pipeline_column_integrated_water_paths():
    """Pipeline dataset has column-integrated water path 2D variables."""
    model = C3DIR(in_channels=4)
    pipeline = C3DIRPipeline(model, device="cpu")
    imager = torch.randn(4, 16, 16)
    ds = pipeline.retrieve(imager)
    for var in ("ice_water_path", "liquid_water_path", "rain_water_path"):
        assert var in ds.data_vars
        assert ds[var].dims == ("y", "x")
