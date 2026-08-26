"""Tests for the BasePipeline abstract base class."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

from planetary_imaging.pipelines.base import BasePipeline


class ConcretePipeline(BasePipeline):
    """Minimal concrete subclass for testing."""

    def _preprocess(self, *args: Any, **kwargs: Any) -> Any:
        return args

    def _postprocess(self, raw_output: Any) -> Any:
        return raw_output

    def _build_output_dataset(self, processed: Any) -> Any:
        return processed


def _make_mock_model() -> MagicMock:
    """Create a mock model that supports .to() and .eval()."""
    model = MagicMock()
    model.to.return_value = model
    model.eval.return_value = model
    return model


class TestBasePipeline:
    """Tests for BasePipeline."""

    def test_cannot_instantiate_directly(self):
        """BasePipeline is abstract and should not be instantiable."""
        model = _make_mock_model()
        with pytest.raises(TypeError):
            BasePipeline(model)  # type: ignore[abstract]

    def test_concrete_subclass_can_be_instantiated(self):
        """A fully implemented subclass should instantiate without error."""
        model = _make_mock_model()
        pipeline = ConcretePipeline(model)
        assert pipeline is not None

    def test_device_property_returns_torch_device(self):
        """The device property should return a torch.device."""
        model = _make_mock_model()
        pipeline = ConcretePipeline(model, device="cpu")
        assert isinstance(pipeline.device, torch.device)
        assert pipeline.device == torch.device("cpu")

    def test_model_property_returns_the_model(self):
        """The model property should return the model passed to __init__."""
        model = _make_mock_model()
        pipeline = ConcretePipeline(model)
        assert pipeline.model is model

    def test_model_moved_to_device_and_set_to_eval(self):
        """Constructor should call model.to(device) and model.eval()."""
        model = _make_mock_model()
        ConcretePipeline(model, device="cpu")
        model.to.assert_called_once_with(torch.device("cpu"))
        model.eval.assert_called_once()
