"""Tests for the GOES-East nowcasting configuration, losses, and preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from planetary_imaging.nowcasting.config import (
    NowcastConfig,
    NowcastCrossFormerConfig,
    NowcastModelConfig,
    NowcastTrainingConfig,
    NowcastVariant,
)
from planetary_imaging.nowcasting.preprocessing import (
    NowcastPreprocessor,
    inverse_log_normal_transform,
    inverse_standard_normal_transform,
    log_normal_transform,
    standard_normal_transform,
)


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestNowcastCrossFormerConfig:
    def test_defaults(self):
        cfg = NowcastCrossFormerConfig()
        assert cfg.stage_dims == (256, 512, 1024, 2048)
        assert cfg.blocks_per_stage == (2, 2, 18, 2)
        assert cfg.heads_per_stage == (8, 16, 32, 64)
        assert cfg.group_size == 7
        assert cfg.lda_intervals == (8, 4, 2, 1)
        assert cfg.mlp_ratio == 4.0
        assert cfg.drop_path_rate == 0.3

    def test_frozen(self):
        cfg = NowcastCrossFormerConfig()
        with pytest.raises(AttributeError):
            cfg.group_size = 14  # type: ignore[misc]


class TestNowcastModelConfig:
    def test_defaults(self):
        cfg = NowcastModelConfig()
        assert cfg.num_abi_channels == 6
        assert cfg.abi_bands == (4, 7, 8, 9, 10, 13)
        assert cfg.resolution_deg == 0.1

    def test_frozen(self):
        cfg = NowcastModelConfig()
        with pytest.raises(AttributeError):
            cfg.resolution_deg = 0.5  # type: ignore[misc]

    def test_grid_height(self):
        cfg = NowcastModelConfig()
        assert cfg.grid_height == 1001

    def test_grid_width(self):
        cfg = NowcastModelConfig()
        assert cfg.grid_width == 921

    def test_era5_channels(self):
        cfg = NowcastModelConfig()
        assert cfg.num_era5_channels == 48

    def test_max_forecast_steps(self):
        cfg = NowcastModelConfig()
        assert cfg.max_forecast_steps == 36


class TestNowcastTrainingConfig:
    def test_defaults(self):
        cfg = NowcastTrainingConfig()
        assert cfg.learning_rate == 1e-4
        assert cfg.batch_size == 128
        assert cfg.epochs == 45
        assert cfg.cosine_t_max == 45
        assert cfg.cosine_eta_min == 1e-6
        assert cfg.grad_clip == 1.0
        assert cfg.missing_threshold == 0.25

    def test_frozen(self):
        cfg = NowcastTrainingConfig()
        with pytest.raises(AttributeError):
            cfg.learning_rate = 0.01  # type: ignore[misc]


class TestNowcastVariant:
    def test_values(self):
        assert NowcastVariant.DOP.value == "dop"
        assert NowcastVariant.DOP_PLUS.value == "dop+"

    def test_is_str(self):
        assert isinstance(NowcastVariant.DOP, str)


class TestNowcastConfig:
    def test_defaults(self):
        cfg = NowcastConfig()
        assert cfg.variant == NowcastVariant.DOP
        assert isinstance(cfg.crossformer, NowcastCrossFormerConfig)
        assert isinstance(cfg.model, NowcastModelConfig)
        assert isinstance(cfg.training, NowcastTrainingConfig)

    def test_frozen(self):
        cfg = NowcastConfig()
        with pytest.raises(AttributeError):
            cfg.variant = NowcastVariant.DOP_PLUS  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Loss tests (require torch)
# ---------------------------------------------------------------------------


class TestLatitudeWeights:
    def test_equator_highest(self):
        torch = pytest.importorskip("torch")
        from planetary_imaging.nowcasting.losses import compute_latitude_weights

        lats = torch.tensor([-60.0, -30.0, 0.0, 30.0, 60.0])
        weights = compute_latitude_weights(lats)
        # Equator (cos 0 = 1) should have the highest weight
        assert weights[2] == weights.max()

    def test_normalized_mean_one(self):
        torch = pytest.importorskip("torch")
        from planetary_imaging.nowcasting.losses import compute_latitude_weights

        lats = torch.linspace(-90, 90, 181)
        weights = compute_latitude_weights(lats)
        assert abs(weights.mean().item() - 1.0) < 1e-5

    def test_symmetric(self):
        torch = pytest.importorskip("torch")
        from planetary_imaging.nowcasting.losses import compute_latitude_weights

        lats = torch.tensor([-45.0, 0.0, 45.0])
        weights = compute_latitude_weights(lats)
        assert abs(weights[0].item() - weights[2].item()) < 1e-6


class TestLatitudeWeightedMSE:
    def test_zero_for_equal(self):
        torch = pytest.importorskip("torch")
        from planetary_imaging.nowcasting.losses import (
            compute_latitude_weights,
            latitude_weighted_mse,
        )

        lats = torch.linspace(-50, 50, 16)
        w = compute_latitude_weights(lats)
        x = torch.randn(2, 3, 16, 8)
        loss = latitude_weighted_mse(x, x, w)
        assert loss.item() == pytest.approx(0.0, abs=1e-7)

    def test_equator_heavier(self):
        torch = pytest.importorskip("torch")
        from planetary_imaging.nowcasting.losses import (
            compute_latitude_weights,
            latitude_weighted_mse,
        )

        # Error only at the equator vs only at a high-latitude row
        lats = torch.tensor([-60.0, 0.0, 60.0])
        w = compute_latitude_weights(lats)

        pred = torch.zeros(1, 1, 3, 1)
        target = torch.zeros(1, 1, 3, 1)

        # Error at equator
        pred_eq = pred.clone()
        pred_eq[0, 0, 1, 0] = 1.0
        loss_eq = latitude_weighted_mse(pred_eq, target, w)

        # Same magnitude error at 60 degrees
        pred_pole = pred.clone()
        pred_pole[0, 0, 0, 0] = 1.0
        loss_pole = latitude_weighted_mse(pred_pole, target, w)

        assert loss_eq.item() > loss_pole.item()


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------


class TestLogNormalTransform:
    def test_roundtrip(self):
        rng = np.random.default_rng(42)
        data = rng.exponential(scale=100, size=1000).astype(np.float64)
        mean_log = float(np.mean(np.log(data + 1e-6)))
        std_log = float(np.std(np.log(data + 1e-6)))
        transformed = log_normal_transform(data, mean_log, std_log)
        reconstructed = inverse_log_normal_transform(transformed, mean_log, std_log)
        np.testing.assert_allclose(reconstructed, data, rtol=1e-5)


class TestStandardNormalTransform:
    def test_roundtrip(self):
        rng = np.random.default_rng(42)
        data = rng.normal(loc=250, scale=20, size=1000).astype(np.float64)
        mean_val = float(np.mean(data))
        std_val = float(np.std(data))
        transformed = standard_normal_transform(data, mean_val, std_val)
        reconstructed = inverse_standard_normal_transform(transformed, mean_val, std_val)
        np.testing.assert_allclose(reconstructed, data, rtol=1e-6)


class TestNowcastPreprocessor:
    @pytest.fixture()
    def fitted_preprocessor(self):
        rng = np.random.default_rng(0)
        bands = (4, 7, 8, 9, 10, 13)
        training_data = {}
        for band in bands:
            if band == 4:
                training_data[band] = rng.exponential(scale=50, size=5000).astype(np.float64)
            else:
                training_data[band] = rng.normal(loc=250, scale=20, size=5000).astype(np.float64)
        pp = NowcastPreprocessor(abi_bands=bands)
        pp.fit(training_data)
        return pp

    def test_transform_shape(self, fitted_preprocessor):
        rng = np.random.default_rng(1)
        h, w = 32, 24
        data = {
            band: rng.random((h, w)).astype(np.float64) * 300
            for band in fitted_preprocessor.abi_bands
        }
        out = fitted_preprocessor.transform(data)
        assert out.shape == (6, h, w)

    def test_fill_missing(self, fitted_preprocessor):
        h, w = 10, 10
        data = {band: np.full((h, w), np.nan) for band in fitted_preprocessor.abi_bands}
        filled = fitted_preprocessor.fill_missing(data)
        for band in fitted_preprocessor.abi_bands:
            assert not np.any(np.isnan(filled[band]))
            np.testing.assert_allclose(
                filled[band],
                fitted_preprocessor.climatological_means[band],
            )

    def test_band4_uses_log_transform(self, fitted_preprocessor):
        assert fitted_preprocessor.stats[4].is_log is True
        for band in (7, 8, 9, 10, 13):
            assert fitted_preprocessor.stats[band].is_log is False

    def test_inverse_transform_roundtrip(self, fitted_preprocessor):
        rng = np.random.default_rng(2)
        h, w = 16, 16
        data = {}
        for band in fitted_preprocessor.abi_bands:
            if band == 4:
                data[band] = rng.exponential(scale=50, size=(h, w)).astype(np.float64)
            else:
                data[band] = rng.normal(loc=250, scale=20, size=(h, w)).astype(np.float64)
        normalized = fitted_preprocessor.transform(data)
        recovered = fitted_preprocessor.inverse_transform(normalized)
        for band in fitted_preprocessor.abi_bands:
            np.testing.assert_allclose(recovered[band], data[band], rtol=1e-4)
