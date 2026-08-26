"""Tests for C3DIR loss functions."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from planetary_imaging.c3dir.losses import (
    C3DIRLoss,
    altitude_mask_weight,
    auxiliary_pixel_loss,
    c3dir_total_loss,
    earthcare_voxel_loss,
    inverse_water_content_log_scale,
    water_content_log_scale,
)

B, K_MASK, K_WC, K_RADII, L, H, W = 2, 4, 3, 2, 80, 8, 8


@pytest.fixture()
def frac_occurrence():
    return torch.rand(L).clamp(min=0.05)


@pytest.fixture()
def valid_mask():
    """Sparse valid mask (~2.2% of voxels)."""
    mask = torch.zeros(B, L, H, W, dtype=torch.bool)
    n_valid = max(1, int(0.022 * B * L * H * W))
    indices = torch.randperm(B * L * H * W)[:n_valid]
    mask.view(-1)[indices] = True
    return mask


@pytest.fixture()
def voxel_tensors(valid_mask):
    """Generate matched prediction/target tensors for voxel loss."""
    pred_masks = torch.randn(B, K_MASK, L, H, W)
    target_masks = torch.randint(0, 2, (B, K_MASK, L, H, W)).float()
    pred_wc = torch.randn(B, K_WC, L, H, W)
    target_wc = torch.randn(B, K_WC, L, H, W)
    pred_radii = torch.randn(B, K_RADII, L, H, W)
    target_radii = torch.randn(B, K_RADII, L, H, W)
    return pred_masks, target_masks, pred_wc, target_wc, pred_radii, target_radii


@pytest.fixture()
def pixel_tensors():
    """Generate matched prediction/target tensors for pixel loss."""
    pred_cloud_mask = torch.randn(B, H, W)
    target_cloud_mask = torch.randint(0, 2, (B, H, W)).float()
    pred_phase = torch.randn(B, H, W)
    target_phase = torch.randint(0, 2, (B, H, W)).float()
    pred_cth = torch.randn(B, H, W)
    target_cth = torch.randn(B, H, W)
    return pred_cloud_mask, target_cloud_mask, pred_phase, target_phase, pred_cth, target_cth


def test_water_content_log_scale_zero():
    result = water_content_log_scale(torch.tensor(0.0))
    assert torch.isclose(result, torch.tensor(0.0), atol=1e-7)


def test_water_content_log_scale_roundtrip():
    w = torch.tensor([1e-6, 1e-4, 1e-2, 1.0, 100.0])
    w_tilde = water_content_log_scale(w)
    w_recovered = inverse_water_content_log_scale(w_tilde)
    assert torch.allclose(w, w_recovered, rtol=1e-5)


def test_water_content_log_scale_monotonic():
    w = torch.tensor([0.0, 1e-6, 1e-4, 1e-2, 1.0, 100.0])
    w_tilde = water_content_log_scale(w)
    diffs = w_tilde[1:] - w_tilde[:-1]
    assert (diffs > 0).all()


def test_altitude_mask_weight_positive_targets():
    target = torch.ones(B, K_MASK, L, H, W)
    frac_occ = torch.rand(L)
    weights = altitude_mask_weight(target, frac_occ, lambda_=0.25)
    assert torch.allclose(weights, torch.ones_like(weights))


def test_altitude_mask_weight_negative_targets():
    target = torch.zeros(B, K_MASK, L, H, W)
    frac_occ = torch.rand(L).clamp(min=0.05)
    weights = altitude_mask_weight(target, frac_occ, lambda_=0.25)
    # With lambda=0.25, neg weight = 0.75 + 0.25 * clamp(f_z, 0.1)
    # Since clamp(f_z, 0.1) <= 1.0, max neg weight = 0.75 + 0.25 = 1.0
    # But for most random values, weight should be < 1.0
    assert (weights <= 1.0).all()
    # With fractional occurrence clamped to min 0.1, weight >= 0.75 + 0.025 = 0.775
    assert (weights >= 0.75 + 0.25 * 0.1 - 1e-6).all()


def test_altitude_mask_weight_lambda_zero():
    target = torch.zeros(B, K_MASK, L, H, W)
    frac_occ = torch.rand(L)
    weights = altitude_mask_weight(target, frac_occ, lambda_=0.0)
    assert torch.allclose(weights, torch.ones_like(weights))


def test_earthcare_voxel_loss_scalar(voxel_tensors, frac_occurrence, valid_mask):
    pred_masks, target_masks, pred_wc, target_wc, pred_radii, target_radii = voxel_tensors
    loss = earthcare_voxel_loss(
        pred_masks, target_masks, pred_wc, target_wc, pred_radii, target_radii,
        frac_occurrence, valid_mask,
    )
    assert loss.ndim == 0
    assert loss.isfinite()


def test_earthcare_voxel_loss_perfect_prediction(frac_occurrence, valid_mask):
    target_masks = torch.randint(0, 2, (B, K_MASK, L, H, W)).float()
    # Perfect logits: large positive for 1, large negative for 0
    pred_masks = target_masks * 20.0 - 10.0

    target_wc = torch.randn(B, K_WC, L, H, W)
    pred_wc = target_wc.clone()

    target_radii = torch.randn(B, K_RADII, L, H, W)
    pred_radii = target_radii.clone()

    loss = earthcare_voxel_loss(
        pred_masks, target_masks, pred_wc, target_wc, pred_radii, target_radii,
        frac_occurrence, valid_mask,
    )

    # Compare against random predictions
    random_loss = earthcare_voxel_loss(
        torch.randn(B, K_MASK, L, H, W),
        target_masks,
        torch.randn(B, K_WC, L, H, W),
        target_wc,
        torch.randn(B, K_RADII, L, H, W),
        target_radii,
        frac_occurrence,
        valid_mask,
    )
    assert loss < random_loss


def test_earthcare_voxel_loss_valid_voxels_only(frac_occurrence, valid_mask):
    target_masks = torch.randint(0, 2, (B, K_MASK, L, H, W)).float()
    pred_masks = torch.randn(B, K_MASK, L, H, W)
    target_wc = torch.randn(B, K_WC, L, H, W)
    pred_wc = torch.randn(B, K_WC, L, H, W)
    target_radii = torch.randn(B, K_RADII, L, H, W)
    pred_radii = torch.randn(B, K_RADII, L, H, W)

    loss1 = earthcare_voxel_loss(
        pred_masks, target_masks, pred_wc, target_wc, pred_radii, target_radii,
        frac_occurrence, valid_mask,
    )

    # Perturb only invalid voxels — loss should not change
    invalid_mask = ~valid_mask
    pred_masks_2 = pred_masks.clone()
    pred_masks_2[:, :] += invalid_mask.unsqueeze(1).float() * 1000.0
    pred_wc_2 = pred_wc.clone()
    pred_wc_2[:, :] += invalid_mask.unsqueeze(1).float() * 1000.0
    pred_radii_2 = pred_radii.clone()
    pred_radii_2[:, :] += invalid_mask.unsqueeze(1).float() * 1000.0

    loss2 = earthcare_voxel_loss(
        pred_masks_2, target_masks, pred_wc_2, target_wc, pred_radii_2, target_radii,
        frac_occurrence, valid_mask,
    )

    assert torch.isclose(loss1, loss2, rtol=1e-5)


def test_auxiliary_pixel_loss_scalar(pixel_tensors):
    loss = auxiliary_pixel_loss(*pixel_tensors)
    assert loss.ndim == 0
    assert loss.isfinite()


def test_auxiliary_pixel_loss_perfect_prediction():
    target_cm = torch.randint(0, 2, (B, H, W)).float()
    pred_cm = target_cm * 20.0 - 10.0
    target_phase = torch.randint(0, 2, (B, H, W)).float()
    pred_phase = target_phase * 20.0 - 10.0
    target_cth = torch.randn(B, H, W)
    pred_cth = target_cth.clone()

    perfect_loss = auxiliary_pixel_loss(pred_cm, target_cm, pred_phase, target_phase,
                                        pred_cth, target_cth)
    random_loss = auxiliary_pixel_loss(torch.randn(B, H, W), target_cm,
                                       torch.randn(B, H, W), target_phase,
                                       torch.randn(B, H, W), target_cth)
    assert perfect_loss < random_loss


def test_c3dir_total_loss_normalization():
    ec_loss = torch.tensor(100.0)
    aux_loss = torch.tensor(50.0)
    n_voxels = 10
    n_pixels = 5

    total = c3dir_total_loss(ec_loss, aux_loss, n_voxels, n_pixels)
    expected = 100.0 / 10 + 50.0 / 5
    assert torch.isclose(total, torch.tensor(expected))


def test_c3dir_loss_module_forward():
    module = C3DIRLoss(gamma_mask=1.0, lambda_weight=0.25, wc_scale=5e-5)

    predictions = {
        "masks": torch.randn(B, K_MASK, L, H, W),
        "water_content": torch.randn(B, K_WC, L, H, W),
        "radii": torch.randn(B, K_RADII, L, H, W),
        "cloud_mask": torch.randn(B, H, W),
        "phase": torch.randn(B, H, W),
        "cloud_top_height": torch.randn(B, H, W),
    }
    targets = {
        "masks": torch.randint(0, 2, (B, K_MASK, L, H, W)).float(),
        "water_content": torch.randn(B, K_WC, L, H, W),
        "radii": torch.randn(B, K_RADII, L, H, W),
        "valid_mask": torch.randint(0, 2, (B, L, H, W)).bool(),
        "cloud_mask": torch.randint(0, 2, (B, H, W)).float(),
        "phase": torch.randint(0, 2, (B, H, W)).float(),
        "cloud_top_height": torch.randn(B, H, W),
    }

    total_loss, metrics = module(predictions, targets)

    assert total_loss.ndim == 0
    assert total_loss.isfinite()
    assert isinstance(metrics, dict)
    assert "ec_loss" in metrics
    assert "aux_loss" in metrics
    assert "total_loss" in metrics
    assert "n_valid_voxels" in metrics
    assert "n_pixels" in metrics


def test_c3dir_loss_gradient_flow():
    module = C3DIRLoss(gamma_mask=1.0, lambda_weight=0.25, wc_scale=5e-5)

    pred_masks = torch.randn(B, K_MASK, L, H, W, requires_grad=True)
    pred_wc = torch.randn(B, K_WC, L, H, W, requires_grad=True)
    pred_radii = torch.randn(B, K_RADII, L, H, W, requires_grad=True)
    pred_cm = torch.randn(B, H, W, requires_grad=True)
    pred_phase = torch.randn(B, H, W, requires_grad=True)
    pred_cth = torch.randn(B, H, W, requires_grad=True)

    predictions = {
        "masks": pred_masks,
        "water_content": pred_wc,
        "radii": pred_radii,
        "cloud_mask": pred_cm,
        "phase": pred_phase,
        "cloud_top_height": pred_cth,
    }
    targets = {
        "masks": torch.randint(0, 2, (B, K_MASK, L, H, W)).float(),
        "water_content": torch.randn(B, K_WC, L, H, W),
        "radii": torch.randn(B, K_RADII, L, H, W),
        "valid_mask": torch.randint(0, 2, (B, L, H, W)).bool(),
        "cloud_mask": torch.randint(0, 2, (B, H, W)).float(),
        "phase": torch.randint(0, 2, (B, H, W)).float(),
        "cloud_top_height": torch.randn(B, H, W),
    }

    total_loss, _ = module(predictions, targets)
    total_loss.backward()

    for param in [pred_masks, pred_wc, pred_radii, pred_cm, pred_phase, pred_cth]:
        assert param.grad is not None
        assert param.grad.isfinite().all()
