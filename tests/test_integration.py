"""Pytest integration tests for planetary-imaging pipelines."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import shift as ndimage_shift

DREAMER_TINY_CONFIG = {
    "deter": 16,
    "stoch_dim": 4,
    "stoch_discrete": 4,
    "cnn_depths": (8, 16, 32, 64),
}


def _generate_synthetic_satellite_image(h: int, w: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y_coords = np.linspace(0, 1, h, dtype=np.float32)
    x_coords = np.linspace(0, 1, w, dtype=np.float32)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
    gradient = 0.3 * yy + 0.2 * xx
    blobs = np.zeros((h, w), dtype=np.float32)
    for _ in range(5):
        cy = rng.uniform(0.1, 0.9) * h
        cx = rng.uniform(0.1, 0.9) * w
        sigma = rng.uniform(h * 0.05, h * 0.15)
        amplitude = rng.uniform(0.2, 0.6)
        blob = amplitude * np.exp(-((yy * h - cy) ** 2 + (xx * w - cx) ** 2) / (2 * sigma**2))
        blobs += blob
    image = gradient + blobs
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    return image.astype(np.float32)


def _generate_shifted_image(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    shifted = ndimage_shift(image, shift=(dy, dx), order=3, mode="reflect")
    return shifted.astype(np.float32)


class TestWindRetrievalIntegration:
    def test_synthetic_image_generation(self):
        image = _generate_synthetic_satellite_image(128, 128, seed=10)
        assert image.shape == (128, 128)
        assert image.dtype == np.float32
        assert np.all(np.isfinite(image))
        assert image.min() >= 0.0
        assert image.max() <= 1.0

    def test_shifted_image_generation(self):
        image = _generate_synthetic_satellite_image(128, 128, seed=10)
        shifted = _generate_shifted_image(image, dx=3.0, dy=-2.0)
        assert shifted.shape == image.shape
        assert shifted.dtype == np.float32
        assert np.all(np.isfinite(shifted))
        assert not np.allclose(image, shifted)

    def test_optical_flow_on_shifted_pair(self):
        try:
            from planetary_imaging.wind.optical_flow import estimate_optical_flow
        except ImportError:
            pytest.skip("planetary_imaging.wind.optical_flow not available")
        image1 = _generate_synthetic_satellite_image(128, 128, seed=10)
        dx_true, dy_true = 3.0, -2.0
        image2 = _generate_shifted_image(image1, dx=dx_true, dy=dy_true)
        flow = estimate_optical_flow(image1, image2)
        assert flow.shape == (128, 128, 2)
        assert np.all(np.isfinite(flow))

    def test_stereo_solver_recovery(self):
        try:
            from planetary_imaging.wind.optical_flow import estimate_optical_flow
        except ImportError:
            pytest.skip("planetary_imaging.wind.optical_flow not available")
        try:
            from planetary_imaging.wind.stereo_solver import recover_wind_vectors
        except ImportError:
            pytest.skip("planetary_imaging.wind.stereo_solver not available")
        image1 = _generate_synthetic_satellite_image(64, 64, seed=20)
        image2 = _generate_shifted_image(image1, dx=2.0, dy=1.5)
        flow = estimate_optical_flow(image1, image2)
        wind_vectors = recover_wind_vectors(flow)
        assert wind_vectors.shape[0] == 64
        assert wind_vectors.shape[1] == 64
        assert np.all(np.isfinite(wind_vectors))


class TestHarmonizationIntegration:
    def test_dreamer_model_forward_pass(self):
        try:
            from planetary_imaging.harmonization.dreamer import DreamerWorldModel
        except ImportError:
            pytest.skip("planetary_imaging.harmonization.dreamer not available")
        model = DreamerWorldModel(**DREAMER_TINY_CONFIG)
        batch_size = 2
        rng = np.random.default_rng(99)
        obs = rng.standard_normal((batch_size, 1, 64, 64)).astype(np.float32)
        output = model.forward(obs)
        assert output.shape[0] == batch_size
        assert np.all(np.isfinite(output))

    def test_gap_filling_with_obs_available_mask(self):
        try:
            from planetary_imaging.harmonization.dreamer import DreamerWorldModel
        except ImportError:
            pytest.skip("planetary_imaging.harmonization.dreamer not available")
        model = DreamerWorldModel(**DREAMER_TINY_CONFIG)
        batch_size = 2
        rng = np.random.default_rng(55)
        obs = rng.standard_normal((batch_size, 1, 64, 64)).astype(np.float32)
        obs_available = rng.random((batch_size, 1, 64, 64)).astype(np.float32) > 0.3
        filled = model.forward(obs, obs_available=obs_available)
        assert filled.shape[0] == batch_size
        assert np.all(np.isfinite(filled))


class TestQualityControlIntegration:
    def test_wind_qc_pipeline(self):
        try:
            from planetary_imaging.qc.wind_qc import run_wind_qc
        except ImportError:
            pytest.skip("planetary_imaging.qc.wind_qc not available")
        rng = np.random.default_rng(77)
        u_wind = rng.standard_normal((64, 64)).astype(np.float32) * 10
        v_wind = rng.standard_normal((64, 64)).astype(np.float32) * 10
        u_wind[10, 10] = 999.0
        v_wind[10, 10] = -999.0
        qc_flags = run_wind_qc(u_wind, v_wind)
        assert qc_flags.shape == (64, 64)
        assert np.all(np.isfinite(qc_flags.astype(np.float32)))

    def test_ir_qc_pipeline(self):
        try:
            from planetary_imaging.qc.ir_qc import run_ir_qc
        except ImportError:
            pytest.skip("planetary_imaging.qc.ir_qc not available")
        rng = np.random.default_rng(88)
        ir_data = rng.uniform(200.0, 300.0, size=(64, 64)).astype(np.float32)
        ir_data[5, 5] = -999.0
        ir_data[20, 20] = 9999.0
        qc_flags = run_ir_qc(ir_data)
        assert qc_flags.shape == (64, 64)
        assert np.all(np.isfinite(qc_flags.astype(np.float32)))
