"""Latitude-weighted loss functions for the GOES-East nowcasting system.

Provides latitude-aware MSE losses that weight equatorial regions more heavily
following the cosine-of-latitude weighting convention.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def compute_latitude_weights(latitudes: torch.Tensor) -> torch.Tensor:
    """Compute cosine-of-latitude weights, normalized so the mean is 1.

    Args:
        latitudes: 1-D tensor of latitude values in degrees.

    Returns:
        1-D tensor of weights with the same shape as *latitudes*, whose mean
        equals 1.  Higher latitudes receive lower weight.
    """
    weights = torch.cos(latitudes * math.pi / 180.0)
    return weights / weights.mean()


def latitude_weighted_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    lat_weights: torch.Tensor,
) -> torch.Tensor:
    """Latitude-weighted mean squared error.

    Args:
        pred: Predicted tensor of shape ``(B, C, H, W)``.
        target: Target tensor of shape ``(B, C, H, W)``.
        lat_weights: 1-D latitude weights of shape ``(H,)``, already
            normalized to have mean 1.

    Returns:
        Scalar weighted MSE loss.
    """
    # Broadcast (H,) -> (1, 1, H, 1)
    w = lat_weights.reshape(1, 1, -1, 1)
    return (w * (pred - target) ** 2).mean()


class NowcastLoss(nn.Module):
    """Latitude-weighted MSE loss for nowcasting.

    Stores the latitude grid and pre-computes weights so they are
    automatically moved to the correct device with the module.

    Args:
        latitudes: 1-D tensor of latitude values in degrees with shape ``(H,)``.
    """

    def __init__(self, latitudes: torch.Tensor) -> None:
        super().__init__()
        weights = compute_latitude_weights(latitudes)
        self.register_buffer("lat_weights", weights)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the latitude-weighted MSE loss.

        Args:
            pred: Predicted tensor of shape ``(B, C, H, W)``.
            target: Target tensor of shape ``(B, C, H, W)``.

        Returns:
            Scalar loss value.
        """
        return latitude_weighted_mse(pred, target, self.lat_weights)

    def per_channel_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the latitude-weighted MSE loss per channel.

        Args:
            pred: Predicted tensor of shape ``(B, C, H, W)``.
            target: Target tensor of shape ``(B, C, H, W)``.

        Returns:
            Tensor of shape ``(C,)`` with the per-channel loss.
        """
        w = self.lat_weights.reshape(1, 1, -1, 1)
        per_pixel = w * (pred - target) ** 2
        # Average over batch, height, width — keep channel dim
        return per_pixel.mean(dim=(0, 2, 3))
