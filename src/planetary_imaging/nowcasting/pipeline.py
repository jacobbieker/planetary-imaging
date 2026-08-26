"""Nowcast inference pipeline.

Wraps :class:`~planetary_imaging.nowcasting.model.GOESNowcaster` with
pre-/post-processing utilities for producing CF-compliant
:class:`xarray.Dataset` forecasts.
"""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import numpy as np
import torch
import xarray as xr

if TYPE_CHECKING:
    from planetary_imaging.nowcasting.model import GOESNowcaster

ABI_CHANNEL_NAMES: list[str] = [
    "channel_02",
    "channel_05",
    "channel_07",
    "channel_09",
    "channel_13",
    "channel_16",
]


class NowcastPipeline:
    """End-to-end inference pipeline for GOES-East nowcasting.

    Handles input assembly, autoregressive rollout, and construction of an
    :class:`xarray.Dataset` with CF-compliant metadata.

    Args:
        model: A :class:`GOESNowcaster` instance.
        device: Torch device string. Defaults to ``"cpu"``.
    """

    def __init__(self, model: GOESNowcaster, device: str = "cpu") -> None:
        """Initialise the pipeline.

        Args:
            model: A trained :class:`GOESNowcaster` instance.
            device: Torch device to run inference on. Defaults to ``"cpu"``.
        """
        self.model = model.to(device)
        self.device = torch.device(device)

    def _assemble_input(
        self,
        goes: torch.Tensor,
        static: torch.Tensor,
        era5: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Concatenate input channels along the channel dimension.

        Args:
            goes: GOES ABI channels, shape ``(B, 6, H, W)``.
            static: Static geographic fields, shape ``(B, 3, H, W)``.
            era5: Optional ERA5 reanalysis fields, shape ``(B, 48, H, W)``.
                When provided the DOP+ (57-channel) input is assembled;
                otherwise the DOP (9-channel) input is returned.

        Returns:
            Assembled input tensor of shape ``(B, 9, H, W)`` (DOP) or
            ``(B, 57, H, W)`` (DOP+).
        """
        parts = [goes, static]
        if era5 is not None:
            parts.append(era5)
        return torch.cat(parts, dim=1)

    def _build_forecast_dataset(
        self,
        predictions: list[torch.Tensor],
        start_time: datetime.datetime,
    ) -> xr.Dataset:
        """Convert a list of prediction tensors into a CF-compliant xarray Dataset.

        Args:
            predictions: List of tensors, each of shape ``(B, 6, H, W)``.
                Only the first batch element (index 0) is used.
            start_time: Forecast initialisation time.

        Returns:
            An :class:`xarray.Dataset` with dimensions
            ``(time, channel, lat, lon)`` and CF-standard attributes.
        """
        # Stack predictions: (n_steps, 6, H, W) from first batch element
        stacked = np.stack([p[0].detach().cpu().numpy() for p in predictions], axis=0)
        n_steps, n_channels, n_lat, n_lon = stacked.shape

        # Build coordinate arrays
        lead_hours = np.arange(1, n_steps + 1)
        valid_times = [start_time + datetime.timedelta(hours=int(h)) for h in lead_hours]
        lats = np.linspace(20.0, 55.0, n_lat)
        lons = np.linspace(-130.0, -60.0, n_lon)

        ds = xr.Dataset(
            data_vars={
                "forecast": (
                    ("time", "channel", "lat", "lon"),
                    stacked,
                    {
                        "long_name": "GOES ABI channel forecast",
                        "units": "K",
                    },
                ),
            },
            coords={
                "time": ("time", valid_times, {"long_name": "forecast valid time"}),
                "channel": ("channel", ABI_CHANNEL_NAMES[:n_channels]),
                "lat": (
                    "lat",
                    lats,
                    {
                        "long_name": "latitude",
                        "units": "degrees_north",
                        "standard_name": "latitude",
                    },
                ),
                "lon": (
                    "lon",
                    lons,
                    {
                        "long_name": "longitude",
                        "units": "degrees_east",
                        "standard_name": "longitude",
                    },
                ),
                "lead_time": (
                    "time",
                    lead_hours.astype("timedelta64[h]"),
                    {
                        "long_name": "forecast lead time",
                        "units": "hours",
                    },
                ),
            },
            attrs={
                "Conventions": "CF-1.10",
                "title": "GOES-East ABI Nowcast",
                "source": "GOESNowcaster (arXiv:2608.20540)",
                "history": f"Generated at {datetime.datetime.now(tz=datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}",
                "forecast_reference_time": str(start_time),
            },
        )
        return ds

    @torch.no_grad()
    def forecast(
        self,
        goes_obs: torch.Tensor,
        static_fields: torch.Tensor,
        era5_fields: torch.Tensor | None = None,
        lead_hours: int = 6,
    ) -> xr.Dataset:
        """Run a full forecast and return an xarray Dataset.

        Args:
            goes_obs: Initial GOES observation, shape ``(B, 6, H, W)``.
            static_fields: Static geographic fields, shape ``(B, 3, H, W)``.
            era5_fields: Optional ERA5 fields for each lead step. Shape
                ``(B, lead_hours, 48, H, W)``. When provided the DOP+ variant
                is used; otherwise DOP.
            lead_hours: Number of 1-hour forecast steps. Defaults to 6.

        Returns:
            An :class:`xarray.Dataset` with forecast results.
        """
        goes_obs = goes_obs.to(self.device)
        static_fields = static_fields.to(self.device)
        if era5_fields is not None:
            era5_fields = era5_fields.to(self.device)

        variant = "dop+" if era5_fields is not None else "dop"
        predictions = self.model.predict_sequence(
            initial_goes=goes_obs,
            static_fields=static_fields,
            era5_sequence=era5_fields,
            n_steps=lead_hours,
            variant=variant,
        )

        start_time = datetime.datetime.now(tz=datetime.timezone.utc)
        return self._build_forecast_dataset(predictions, start_time)
