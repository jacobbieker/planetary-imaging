"""C3DIR inference pipeline.

High-level interface for running C3DIR model inference and producing
xarray Datasets with physically meaningful coordinates and metadata.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

if TYPE_CHECKING:
    import torch

    from planetary_imaging.c3dir.model import C3DIR


class C3DIRPipeline:
    """Inference pipeline for C3DIR model.

    Wraps a trained C3DIR model to produce xarray Datasets with
    vertically-resolved 3D cloud properties from satellite imager data.

    Args:
        model: A C3DIR model instance (pretrained weights should be loaded).
        device: Device to run inference on (e.g. "cpu", "cuda:0").
    """

    def __init__(self, model: C3DIR, device: str = "cpu") -> None:
        import torch as _torch

        self.device = _torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()

    def retrieve(
        self,
        imager_data: torch.Tensor,
        gfs_data: torch.Tensor | None = None,
        satellite_name: str = "goes-19",
    ) -> xr.Dataset:
        """Run C3DIR retrieval and return an xarray Dataset.

        Args:
            imager_data: Satellite imager tensor of shape (C_img, H, W).
            gfs_data: Optional GFS auxiliary tensor of shape (C_gfs, H, W).
                Concatenated along the channel dimension if provided.
            satellite_name: Name of the source satellite instrument.

        Returns:
            xarray Dataset with 3D cloud property variables on an altitude
            grid (80 levels, 0-20 km at 0.25 km spacing), plus column-integrated
            water path variables.
        """
        import torch as _torch

        # Concatenate imager and GFS data along channel dimension
        if gfs_data is not None:
            x = _torch.cat([imager_data, gfs_data], dim=0)
        else:
            x = imager_data

        # Add batch dimension and move to device
        x = x.unsqueeze(0).to(self.device)

        with _torch.no_grad():
            preds = self.model.predict(x)

        # Move to CPU and convert to numpy
        masks = preds["masks"][0].cpu().numpy()
        wc = preds["water_content"][0].cpu().numpy()
        radii = preds["effective_radii"][0].cpu().numpy()

        # Build coordinates
        num_levels = masks.shape[1]
        altitude = np.linspace(0.0, 20.0, num_levels, endpoint=False) + 0.125
        ny, nx = masks.shape[2], masks.shape[3]
        y_coords = np.arange(ny)
        x_coords = np.arange(nx)

        dims_3d = ("level", "y", "x")
        dims_2d = ("y", "x")

        # Column-integrated water paths
        wp = self.model.column_integrate(preds["water_content"])
        wp_np = wp[0].cpu().numpy()

        ds = xr.Dataset(
            data_vars={
                "any_hydrometeor_mask": (dims_3d, masks[0]),
                "ice_mask": (dims_3d, masks[1]),
                "liquid_mask": (dims_3d, masks[2]),
                "rain_mask": (dims_3d, masks[3]),
                "ice_water_content": (dims_3d, wc[0]),
                "liquid_water_content": (dims_3d, wc[1]),
                "rain_water_content": (dims_3d, wc[2]),
                "ice_effective_radius": (dims_3d, radii[0]),
                "liquid_effective_radius": (dims_3d, radii[1]),
                "ice_water_path": (dims_2d, wp_np[0]),
                "liquid_water_path": (dims_2d, wp_np[1]),
                "rain_water_path": (dims_2d, wp_np[2]),
            },
            coords={
                "altitude": ("level", altitude),
                "y": y_coords,
                "x": x_coords,
            },
            attrs={
                "source": "C3DIR",
                "reference": "White et al. 2026 arXiv:2607.16929",
                "satellite": satellite_name,
            },
        )

        return ds
