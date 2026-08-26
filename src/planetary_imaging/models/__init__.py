"""Unified access point for all planetary imaging model architectures.

Re-exports model classes from their implementation modules for convenient access:

    from planetary_imaging.models import DreamerWorldModel, GOESNowcaster, C3DIR
"""
from __future__ import annotations


_REGISTRY: dict[str, str] = {
    "DreamerWorldModel": "planetary_imaging.harmonization.model",
    "GOESNowcaster": "planetary_imaging.nowcasting.model",
    "C3DIR": "planetary_imaging.c3dir.model",
    "CrossFormerEncoder": "planetary_imaging.nowcasting.crossformer",
    "AsymmetricUNet": "planetary_imaging.c3dir.unet",
    "RAFTFlowEstimator": "planetary_imaging.optical_flow.raft_flow",
    "SatelliteEncoder": "planetary_imaging.harmonization.encoder",
    "IRDecoder": "planetary_imaging.harmonization.decoder",
    "RSSM": "planetary_imaging.harmonization.rssm",
}


def __getattr__(name: str):  # type: ignore[no-untyped-def]
    """Lazy import models to avoid loading torch at package import time."""
    if name in _REGISTRY:
        import importlib

        module = importlib.import_module(_REGISTRY[name])
        return getattr(module, name)
    raise AttributeError(f"module 'planetary_imaging.models' has no attribute {name!r}")


__all__ = [
    "DreamerWorldModel",
    "GOESNowcaster",
    "C3DIR",
    "CrossFormerEncoder",
    "AsymmetricUNet",
    "RAFTFlowEstimator",
    "SatelliteEncoder",
    "IRDecoder",
    "RSSM",
]
