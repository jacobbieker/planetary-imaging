"""Tests for C3DIR configuration, satellite stems, and depth-to-space."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from planetary_imaging.c3dir.config import (
    C3DIRConfig,
    C3DIRTrainingConfig,
    GOES_16_CONFIG,
    GOES_18_CONFIG,
    GOES_19_CONFIG,
    GFSInputConfig,
    HIMAWARI_9_CONFIG,
    SEVIRI_CONFIG,
)

torch = pytest.importorskip("torch")


# -- C3DIRConfig tests --


class TestC3DIRConfig:
    def test_frozen(self):
        cfg = C3DIRConfig()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.num_vertical_levels = 99  # type: ignore[misc]

    def test_default_values(self):
        cfg = C3DIRConfig()
        assert cfg.num_vertical_levels == 80
        assert cfg.vertical_spacing_km == 0.25
        assert cfg.altitude_min_km == -0.125
        assert cfg.altitude_max_km == 19.875
        assert cfg.num_output_vars == 9
        assert cfg.num_mask_vars == 4
        assert cfg.num_wc_vars == 3
        assert cfg.num_radii_vars == 2
        assert cfg.water_content_scale == 5e-5
        assert cfg.dropout_rate == 0.125
        assert cfg.max_stochastic_depth == 0.25
        assert cfg.convnext_kernel == 5
        assert cfg.encoder_dims == (64, 128, 256)
        assert cfg.decoder_dim == 256
        assert cfg.stem_dim == 64
        assert cfg.patch_size == 64
        assert cfg.input_resolution_km == 2.0

    def test_num_output_vars_decomposition(self):
        cfg = C3DIRConfig()
        assert cfg.num_output_vars == cfg.num_mask_vars + cfg.num_wc_vars + cfg.num_radii_vars
        assert cfg.num_output_vars == 4 + 3 + 2

    def test_altitude_levels_property(self):
        cfg = C3DIRConfig()
        levels = cfg.altitude_levels
        assert levels.shape == (80,)
        assert np.isclose(levels[0], -0.125)
        assert np.isclose(levels[-1], 19.875)
        # Verify spacing is approximately 0.25 km
        diffs = np.diff(levels)
        assert np.allclose(diffs, 0.25, atol=1e-10)


# -- Satellite config tests --


class TestSatelliteConfigs:
    def test_goes_16_channels(self):
        assert GOES_16_CONFIG.num_channels == 16
        assert len(GOES_16_CONFIG.channel_wavelengths_um) == 16

    def test_goes_18_channels(self):
        assert GOES_18_CONFIG.num_channels == 16
        assert len(GOES_18_CONFIG.channel_wavelengths_um) == 16

    def test_goes_19_channels(self):
        assert GOES_19_CONFIG.num_channels == 16
        assert len(GOES_19_CONFIG.channel_wavelengths_um) == 16

    def test_seviri_channels(self):
        assert SEVIRI_CONFIG.num_channels == 11
        assert len(SEVIRI_CONFIG.channel_wavelengths_um) == 11

    def test_himawari_9_channels(self):
        assert HIMAWARI_9_CONFIG.num_channels == 16
        assert len(HIMAWARI_9_CONFIG.channel_wavelengths_um) == 16


# -- GFSInputConfig tests --


class TestGFSInputConfig:
    def test_total_channels(self):
        gfs = GFSInputConfig()
        assert gfs.total_channels == 24
        assert gfs.total_channels == gfs.num_pressure_levels * gfs.vars_per_level + gfs.surface_vars

    def test_frozen(self):
        gfs = GFSInputConfig()
        with pytest.raises(dataclasses.FrozenInstanceError):
            gfs.num_pressure_levels = 5  # type: ignore[misc]


# -- Training config tests --


class TestTrainingConfig:
    def test_defaults_match_paper(self):
        cfg = C3DIRTrainingConfig()
        assert cfg.lr == 1e-3
        assert cfg.min_lr == 1e-6
        assert cfg.weight_decay == 0.1
        assert cfg.total_steps == 200_000
        assert cfg.batch_size == 1024
        assert cfg.gamma_mask == 1.0
        assert cfg.lambda_weight == 0.25

    def test_frozen(self):
        cfg = C3DIRTrainingConfig()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.lr = 0.5  # type: ignore[misc]


# -- SatelliteStem tests --


class TestSatelliteStem:
    def test_output_shape(self):
        from planetary_imaging.c3dir.stems import SatelliteStem

        stem = SatelliteStem(num_input_channels=40, stem_dim=64, kernel_size=5)
        x = torch.randn(2, 40, 32, 32)
        out = stem(x)
        assert out.shape == (2, 64, 32, 32)


# -- MultiSatelliteStemRegistry tests --


class TestMultiSatelliteStemRegistry:
    def test_lookup_by_name(self):
        from planetary_imaging.c3dir.stems import MultiSatelliteStemRegistry

        gfs = GFSInputConfig()
        sat_configs = {
            "GOES-16": GOES_16_CONFIG,
            "SEVIRI": SEVIRI_CONFIG,
        }
        registry = MultiSatelliteStemRegistry(sat_configs, gfs, stem_dim=64)

        # GOES-16: 16 sat channels + 24 GFS channels = 40
        x_goes = torch.randn(2, 40, 8, 8)
        out_goes = registry(x_goes, "GOES-16")
        assert out_goes.shape == (2, 64, 8, 8)

        # SEVIRI: 11 sat channels + 24 GFS channels = 35
        x_seviri = torch.randn(2, 35, 8, 8)
        out_seviri = registry(x_seviri, "SEVIRI")
        assert out_seviri.shape == (2, 64, 8, 8)


# -- DepthToSpace tests --


class TestDepthToSpace:
    def test_reshape(self):
        from planetary_imaging.c3dir.stems import DepthToSpace

        d2s = DepthToSpace(num_vars=9, num_levels=80)
        x = torch.randn(2, 720, 8, 8)
        out = d2s(x)
        assert out.shape == (2, 9, 80, 8, 8)

    def test_split_outputs(self):
        from planetary_imaging.c3dir.stems import DepthToSpace

        d2s = DepthToSpace(num_vars=9, num_levels=80)
        x = torch.randn(2, 720, 8, 8)
        volume = d2s(x)
        splits = d2s.split_outputs(volume)

        assert set(splits.keys()) == {"masks", "water_content", "effective_radii"}
        assert splits["masks"].shape == (2, 4, 80, 8, 8)
        assert splits["water_content"].shape == (2, 3, 80, 8, 8)
        assert splits["effective_radii"].shape == (2, 2, 80, 8, 8)
