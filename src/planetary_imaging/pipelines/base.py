"""Abstract base class for inference pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    import xarray as xr


class BasePipeline(ABC):
    """Abstract base for model inference pipelines.

    Provides a common interface for preprocessing, inference, and
    postprocessing across harmonization, nowcasting, and c3dir pipelines.

    Args:
        model: A PyTorch model (or compatible object) to run inference with.
        device: Device string (e.g. ``"cpu"``, ``"cuda:0"``).
    """

    def __init__(self, model: Any, device: str = "cpu") -> None:
        import torch

        self._model = model
        self._device = torch.device(device)
        self._model.to(self._device)
        self._model.eval()

    @abstractmethod
    def _preprocess(self, *args: Any, **kwargs: Any) -> Any:
        """Transform raw input data into model-ready tensors."""

    @abstractmethod
    def _postprocess(self, raw_output: Any) -> Any:
        """Transform model output into user-facing format."""

    @abstractmethod
    def _build_output_dataset(self, processed: Any) -> xr.Dataset:
        """Package processed output as an xarray Dataset with CF metadata."""

    @property
    def device(self) -> torch.device:
        """The torch device the model is placed on."""
        return self._device

    @property
    def model(self) -> Any:
        """The underlying model instance."""
        return self._model
