"""Shared test fixtures and helpers for planetary-imaging tests."""
from __future__ import annotations

import numpy as np
import pytest

# ============================================================
# Torch availability
# ============================================================


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


# ============================================================
# NumPy fixtures
# ============================================================


@pytest.fixture
def rng():
    """Seeded random number generator for reproducible tests."""
    return np.random.default_rng(42)


@pytest.fixture
def small_bt_image(rng):
    """Small synthetic brightness temperature image (64x64)."""
    return rng.uniform(200, 300, (64, 64)).astype(np.float32)


# ============================================================
# Torch fixtures (only if torch available)
# ============================================================

if _torch_available():
    import torch

    @pytest.fixture
    def torch_device():
        """Default torch device for tests."""
        return torch.device("cpu")

    @pytest.fixture
    def random_tensor_2d():
        """Factory fixture for random 2D tensors."""

        def _make(batch=2, channels=6, height=64, width=64):
            return torch.randn(batch, channels, height, width)

        return _make

    @pytest.fixture
    def random_mask_tensor():
        """Factory fixture for random binary mask tensors."""

        def _make(*shape):
            return torch.randint(0, 2, shape).float()

        return _make

    @pytest.fixture
    def small_harmonization_config():
        """Small DreamerWorldModel config for fast tests."""
        from planetary_imaging.harmonization.config import (
            DecoderConfig,
            EncoderConfig,
            ModelConfig,
            RSSMConfig,
            TrainingConfig,
        )

        return ModelConfig(
            rssm=RSSMConfig(deter_dim=16, stoch_dim=4, stoch_discrete=4, hidden_dim=16),
            encoder=EncoderConfig(cnn_depths=(8, 16, 32, 64), satellite_embed_dim=8),
            decoder=DecoderConfig(cnn_depths=(64, 32, 16, 8)),
            training=TrainingConfig(),
        )

    @pytest.fixture
    def small_crossformer_config():
        """Small CrossFormerConfig for fast tests."""
        from planetary_imaging.nowcasting.crossformer import CrossFormerConfig

        return CrossFormerConfig(
            stage_dims=(16, 32, 64, 128),
            blocks_per_stage=(1, 1, 2, 1),
            heads_per_stage=(2, 4, 8, 16),
            drop_path_rate=0.1,
        )

    @pytest.fixture
    def small_c3dir_model():
        """Small C3DIR model for fast tests."""
        from planetary_imaging.c3dir.model import C3DIR

        return C3DIR(
            in_channels=4,
            num_levels=8,
            num_output_vars=9,
            stem_dim=8,
            encoder_dims=(8, 16, 32),
            decoder_dim=32,
        )
