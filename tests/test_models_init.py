"""Tests for the planetary_imaging.models re-export layer."""
from __future__ import annotations

import importlib

import pytest


@pytest.fixture()
def models_module():
    """Import and return the planetary_imaging.models module."""
    return importlib.import_module("planetary_imaging.models")


def test_models_all_exports(models_module):
    """``__all__`` contains every expected model name."""
    expected = {
        "DreamerWorldModel",
        "GOESNowcaster",
        "C3DIR",
        "CrossFormerEncoder",
        "AsymmetricUNet",
        "RAFTFlowEstimator",
        "SatelliteEncoder",
        "IRDecoder",
        "RSSM",
    }
    assert set(models_module.__all__) == expected


_torch_available = importlib.util.find_spec("torch") is not None
_skip_no_torch = pytest.mark.skipif(not _torch_available, reason="torch not installed")

_harmonization_available = importlib.util.find_spec("planetary_imaging.harmonization") is not None
_skip_no_harmonization = pytest.mark.skipif(
    not _harmonization_available, reason="harmonization subpackage not available"
)

_nowcasting_available = importlib.util.find_spec("planetary_imaging.nowcasting") is not None
_skip_no_nowcasting = pytest.mark.skipif(
    not _nowcasting_available, reason="nowcasting subpackage not available"
)

_c3dir_available = importlib.util.find_spec("planetary_imaging.c3dir") is not None
_skip_no_c3dir = pytest.mark.skipif(
    not _c3dir_available, reason="c3dir subpackage not available"
)


@_skip_no_torch
@_skip_no_harmonization
def test_lazy_import_dreamer():
    """Lazily importing DreamerWorldModel resolves to the correct class."""
    from planetary_imaging.models import DreamerWorldModel

    assert DreamerWorldModel is not None
    assert DreamerWorldModel.__name__ == "DreamerWorldModel"


@_skip_no_torch
@_skip_no_nowcasting
def test_lazy_import_nowcaster():
    """Lazily importing GOESNowcaster resolves to the correct class."""
    from planetary_imaging.models import GOESNowcaster

    assert GOESNowcaster is not None
    assert GOESNowcaster.__name__ == "GOESNowcaster"


@_skip_no_torch
@_skip_no_c3dir
def test_lazy_import_c3dir():
    """Lazily importing C3DIR resolves to the correct class."""
    from planetary_imaging.models import C3DIR

    assert C3DIR is not None
    assert C3DIR.__name__ == "C3DIR"


@_skip_no_torch
@_skip_no_nowcasting
def test_lazy_import_crossformer():
    """Lazily importing CrossFormerEncoder resolves to the correct class."""
    from planetary_imaging.models import CrossFormerEncoder

    assert CrossFormerEncoder is not None
    assert CrossFormerEncoder.__name__ == "CrossFormerEncoder"


@_skip_no_torch
@_skip_no_c3dir
def test_lazy_import_unet():
    """Lazily importing AsymmetricUNet resolves to the correct class."""
    from planetary_imaging.models import AsymmetricUNet

    assert AsymmetricUNet is not None
    assert AsymmetricUNet.__name__ == "AsymmetricUNet"


def test_invalid_attribute(models_module):
    """Accessing a non-existent attribute raises ``AttributeError``."""
    with pytest.raises(AttributeError, match="NonExistent"):
        getattr(models_module, "NonExistent")


@_skip_no_c3dir
def test_common_exports():
    """Common building blocks can be imported from ``models.common``."""
    from planetary_imaging.models.common import ConvNeXtBlock, DropPath

    assert ConvNeXtBlock is not None
    assert DropPath is not None
