"""Common model building blocks shared across architectures."""
from __future__ import annotations

from planetary_imaging.c3dir.convnext import ConvNeXtBlock, DropPath

# After nn/blocks.py is merged, these should import from planetary_imaging.nn.blocks instead

__all__ = ["ConvNeXtBlock", "DropPath"]
