"""Loss functions for C3DIR 3D cloud retrieval model.

Implements the multi-task loss from White et al. (2026) combining EarthCARE
voxel-level losses (masks, water content, effective radii) with auxiliary
pixel-level losses (cloud mask, phase, cloud-top height).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812


def water_content_log_scale(w: torch.Tensor, s: float = 5e-5) -> torch.Tensor:
    """Apply log-scale transformation to water content (Eq. 5).

    Transforms water content values via w_tilde = log10(1 + w / s), which
    compresses the large dynamic range of cloud water content into a more
    manageable scale for neural network training.

    Args:
        w: Water content tensor (non-negative values).
        s: Scale parameter controlling the transition between linear and
            logarithmic regimes. Defaults to 5e-5.

    Returns:
        Log-scaled water content tensor.
    """
    return torch.log10(1.0 + w / s)


def inverse_water_content_log_scale(w_tilde: torch.Tensor, s: float = 5e-5) -> torch.Tensor:
    """Invert the log-scale water content transformation.

    Recovers original water content via w = s * (10^w_tilde - 1).

    Args:
        w_tilde: Log-scaled water content tensor.
        s: Scale parameter (must match the forward transform). Defaults to 5e-5.

    Returns:
        Original-scale water content tensor.
    """
    return s * (torch.pow(10.0, w_tilde) - 1.0)


def altitude_mask_weight(
    target_mask: torch.Tensor,
    fractional_occurrence: torch.Tensor,
    lambda_: float = 0.25,
) -> torch.Tensor:
    """Compute per-voxel weights for mask BCE loss (Eq. 2).

    Positive (cloudy) voxels receive weight 1.0. Negative (clear) voxels
    receive a reduced weight that depends on the fractional occurrence of
    hydrometeors at each altitude level, preventing the large number of
    clear-sky voxels from dominating the loss.

    Args:
        target_mask: Binary mask tensor of shape (B, K, L, H, W) where K is
            the number of hydrometeor classes and L is the number of altitude
            levels.
        fractional_occurrence: Fractional occurrence of hydrometeors at each
            altitude. Shape (L,) for shared weights or (K, L) for per-class
            weights.
        lambda_: Weighting parameter controlling how much altitude-dependent
            down-weighting is applied to negative voxels. When 0, all negative
            voxels get weight 1.0. Defaults to 0.25.

    Returns:
        Weight tensor with the same shape as target_mask.
    """
    f_z = torch.clamp(fractional_occurrence, min=0.1)

    # Reshape for broadcasting to (B, K, L, H, W)
    if f_z.ndim == 1:
        f_z = f_z[None, None, :, None, None]
    elif f_z.ndim == 2:
        f_z = f_z[None, :, :, None, None]

    neg_weight = (1.0 - lambda_) + lambda_ * f_z
    is_positive = target_mask > 0
    return torch.where(is_positive, torch.ones_like(target_mask, dtype=torch.float32), neg_weight)


def earthcare_voxel_loss(
    pred_masks: torch.Tensor,
    target_masks: torch.Tensor,
    pred_wc: torch.Tensor,
    target_wc: torch.Tensor,
    pred_radii: torch.Tensor,
    target_radii: torch.Tensor,
    frac_occurrence: torch.Tensor,
    valid_mask: torch.Tensor,
    gamma_mask: float = 1.0,
    lambda_weight: float = 0.25,
) -> torch.Tensor:
    """Compute EarthCARE voxel-level loss (Eq. 1).

    Combines weighted BCE for hydrometeor masks, MSE for water content, and
    MSE for effective radii, averaged over valid voxels only.

    Args:
        pred_masks: Predicted mask logits of shape (B, 4, 80, H, W).
        target_masks: Binary target masks of shape (B, 4, 80, H, W).
        pred_wc: Predicted log-scaled water content of shape (B, 3, 80, H, W).
        target_wc: Target log-scaled water content of shape (B, 3, 80, H, W).
        pred_radii: Predicted effective radii of shape (B, 2, 80, H, W).
        target_radii: Target effective radii of shape (B, 2, 80, H, W).
        frac_occurrence: Fractional occurrence for altitude weighting, shape
            (80,) or (4, 80).
        valid_mask: Boolean mask of shape (B, 80, H, W) indicating where
            EarthCARE labels exist.
        gamma_mask: Scaling factor for the mask BCE loss. Defaults to 1.0.
        lambda_weight: Lambda parameter for altitude mask weighting.
            Defaults to 0.25.

    Returns:
        Scalar loss tensor (sum over valid voxels, not normalized by count).
    """
    # (B, 80, H, W) -> (B, 1, 80, H, W) float for masking arithmetic
    valid_float = valid_mask.unsqueeze(1).float()

    # --- Mask BCE loss ---
    mask_weights = altitude_mask_weight(target_masks, frac_occurrence, lambda_=lambda_weight)
    bce = F.binary_cross_entropy_with_logits(
        pred_masks, target_masks.float(), reduction="none",
    )
    mask_loss = (bce * mask_weights * valid_float).sum()

    # --- Water content MSE loss ---
    wc_loss = (((pred_wc - target_wc) ** 2) * valid_float).sum()

    # --- Effective radii MSE loss ---
    radii_loss = (((pred_radii - target_radii) ** 2) * valid_float).sum()

    return gamma_mask * mask_loss + wc_loss + radii_loss


def auxiliary_pixel_loss(
    pred_cloud_mask: torch.Tensor,
    target_cloud_mask: torch.Tensor,
    pred_phase: torch.Tensor,
    target_phase: torch.Tensor,
    pred_cth: torch.Tensor,
    target_cth: torch.Tensor,
) -> torch.Tensor:
    """Compute auxiliary pixel-level loss (Eq. 3).

    Combines BCE for cloud mask, BCE for cloud phase, and MSE for cloud-top
    height. All inputs are pixel-level with shape (B, H, W).

    Args:
        pred_cloud_mask: Predicted cloud mask logits of shape (B, H, W).
        target_cloud_mask: Binary target cloud mask of shape (B, H, W).
        pred_phase: Predicted cloud phase logits of shape (B, H, W).
        target_phase: Binary target cloud phase of shape (B, H, W).
        pred_cth: Predicted cloud-top height of shape (B, H, W).
        target_cth: Target cloud-top height of shape (B, H, W).

    Returns:
        Scalar loss tensor (sum over all pixels, not normalized by count).
    """
    cloud_mask_loss = F.binary_cross_entropy_with_logits(
        pred_cloud_mask, target_cloud_mask.float(), reduction="sum",
    )
    phase_loss = F.binary_cross_entropy_with_logits(
        pred_phase, target_phase.float(), reduction="sum",
    )
    cth_loss = F.mse_loss(pred_cth, target_cth, reduction="sum")

    return cloud_mask_loss + phase_loss + cth_loss


def c3dir_total_loss(
    ec_loss: torch.Tensor,
    aux_loss: torch.Tensor,
    n_voxels: int | torch.Tensor,
    n_pixels: int | torch.Tensor,
) -> torch.Tensor:
    """Compute the total C3DIR loss with normalization (Eq. 4).

    Normalizes the EarthCARE voxel loss by the number of valid voxels and
    the auxiliary pixel loss by the number of pixels.

    Args:
        ec_loss: EarthCARE voxel-level loss (unnormalized sum).
        aux_loss: Auxiliary pixel-level loss (unnormalized sum).
        n_voxels: Number of valid voxels for normalization.
        n_pixels: Number of pixels for normalization.

    Returns:
        Scalar total loss.
    """
    return ec_loss / n_voxels + aux_loss / n_pixels


class C3DIRLoss(nn.Module):
    """Multi-task loss module for the C3DIR 3D cloud retrieval model.

    Wraps the EarthCARE voxel-level and auxiliary pixel-level losses into
    a single module with configurable hyperparameters. Returns both the
    total loss and a dictionary of per-component metrics.

    Args:
        gamma_mask: Scaling factor for mask BCE loss in the voxel loss.
            Defaults to 1.0.
        lambda_weight: Lambda parameter for altitude-dependent mask weighting.
            Defaults to 0.25.
        wc_scale: Scale parameter for water content log transformation.
            Defaults to 5e-5.
        n_altitude_levels: Number of altitude levels. Defaults to 80.
    """

    def __init__(
        self,
        gamma_mask: float = 1.0,
        lambda_weight: float = 0.25,
        wc_scale: float = 5e-5,
        n_altitude_levels: int = 80,
    ) -> None:
        super().__init__()
        self.gamma_mask = gamma_mask
        self.lambda_weight = lambda_weight
        self.wc_scale = wc_scale

        # Register fractional occurrence as a buffer (set from data, not learned)
        self.register_buffer(
            "fractional_occurrence",
            torch.ones(n_altitude_levels) * 0.5,
        )

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute total C3DIR loss and component metrics.

        Args:
            predictions: Dictionary with keys:
                - "masks": (B, 4, 80, H, W) logits
                - "water_content": (B, 3, 80, H, W) log-scaled
                - "radii": (B, 2, 80, H, W)
                - "cloud_mask": (B, H, W) logits
                - "phase": (B, H, W) logits
                - "cloud_top_height": (B, H, W)
            targets: Dictionary with keys:
                - "masks": (B, 4, 80, H, W) binary
                - "water_content": (B, 3, 80, H, W) log-scaled
                - "radii": (B, 2, 80, H, W)
                - "valid_mask": (B, 80, H, W) bool
                - "cloud_mask": (B, H, W) binary
                - "phase": (B, H, W) binary
                - "cloud_top_height": (B, H, W)

        Returns:
            Tuple of (total_loss, metrics_dict) where metrics_dict contains
            scalar tensors for "ec_loss", "aux_loss", "total_loss",
            "n_valid_voxels", and "n_pixels".
        """
        valid_mask = targets["valid_mask"]

        ec_loss = earthcare_voxel_loss(
            pred_masks=predictions["masks"],
            target_masks=targets["masks"],
            pred_wc=predictions["water_content"],
            target_wc=targets["water_content"],
            pred_radii=predictions["radii"],
            target_radii=targets["radii"],
            frac_occurrence=self.fractional_occurrence,
            valid_mask=valid_mask,
            gamma_mask=self.gamma_mask,
            lambda_weight=self.lambda_weight,
        )

        aux_loss = auxiliary_pixel_loss(
            pred_cloud_mask=predictions["cloud_mask"],
            target_cloud_mask=targets["cloud_mask"],
            pred_phase=predictions["phase"],
            target_phase=targets["phase"],
            pred_cth=predictions["cloud_top_height"],
            target_cth=targets["cloud_top_height"],
        )

        n_voxels = valid_mask.sum().clamp(min=1)
        b, h, w = predictions["cloud_mask"].shape
        n_pixels = b * h * w

        total_loss = c3dir_total_loss(ec_loss, aux_loss, n_voxels, n_pixels)

        metrics = {
            "ec_loss": ec_loss.detach(),
            "aux_loss": aux_loss.detach(),
            "total_loss": total_loss.detach(),
            "n_valid_voxels": n_voxels.detach(),
            "n_pixels": torch.tensor(n_pixels, dtype=torch.float32, device=ec_loss.device),
        }

        return total_loss, metrics
