"""Blending utilities for multi-satellite prediction fusion."""

from __future__ import annotations

import math

import torch


def compute_distance_weights(distances: torch.Tensor) -> torch.Tensor:
    """Compute cos-squared distance-based weights, normalized to sum to 1."""
    max_dist = distances.max(dim=-1, keepdim=True).values.clamp(min=1e-8)
    normalized = distances / max_dist * (math.pi / 2)
    weights = torch.cos(normalized) ** 2
    weight_sum = weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return weights / weight_sum


def blend_predictions(predictions: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Blend multiple satellite predictions using weighted averaging."""
    if weights.dim() == 2:
        weights = weights[:, :, None, None, None]
    return (predictions * weights).sum(dim=1)
