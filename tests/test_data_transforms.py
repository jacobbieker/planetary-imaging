"""Tests for shared data normalization transforms."""

from __future__ import annotations

import numpy as np

from planetary_imaging.data.transforms import (
    inverse_log_normal_transform,
    inverse_standard_normal_transform,
    log_normal_transform,
    standard_normal_transform,
)


class TestLogNormalTransform:
    """Tests for log_normal_transform and its inverse."""

    def test_roundtrip(self):
        """Forward then inverse should recover the original data."""
        data = np.array([1.0, 2.0, 3.0, 10.0, 100.0], dtype=np.float64)
        mean, std = 0.5, 2.0
        transformed = log_normal_transform(data, mean=mean, std=std)
        recovered = inverse_log_normal_transform(transformed, mean=mean, std=std)
        np.testing.assert_allclose(recovered, data, rtol=1e-5)

    def test_zero_input_does_not_error(self):
        """Zero input should not produce -inf thanks to epsilon."""
        data = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        result = log_normal_transform(data)
        assert np.all(np.isfinite(result))

    def test_preserves_float32_dtype(self):
        """Output dtype should match input dtype (float32)."""
        data = np.array([1.0, 5.0, 10.0], dtype=np.float32)
        result = log_normal_transform(data)
        assert result.dtype == np.float32


class TestStandardNormalTransform:
    """Tests for standard_normal_transform and its inverse."""

    def test_roundtrip(self):
        """Forward then inverse should recover the original data."""
        data = np.array([10.0, 20.0, 30.0], dtype=np.float64)
        mean, std = 20.0, 10.0
        transformed = standard_normal_transform(data, mean=mean, std=std)
        recovered = inverse_standard_normal_transform(transformed, mean=mean, std=std)
        np.testing.assert_allclose(recovered, data, rtol=1e-7)

    def test_array_input(self):
        """Should work with multi-dimensional arrays."""
        data = np.arange(12, dtype=np.float64).reshape(3, 4)
        mean, std = 5.5, 3.5
        result = standard_normal_transform(data, mean=mean, std=std)
        expected = (data - mean) / std
        np.testing.assert_allclose(result, expected)

    def test_preserves_float32_dtype(self):
        """Output dtype should match input dtype (float32)."""
        data = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = standard_normal_transform(data, mean=1.0, std=1.0)
        assert result.dtype == np.float32
