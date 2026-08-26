"""Configuration dataclasses for C3DIR (Cloud 3-Dimensional Imager Retrieval).

Based on arXiv:2607.16929.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class C3DIRConfig:
    """Main configuration for the C3DIR model.

    Attributes:
        num_vertical_levels: Number of vertical levels in the output volume.
        vertical_spacing_km: Spacing between vertical levels in km.
        altitude_min_km: Minimum altitude in km.
        altitude_max_km: Maximum altitude in km.
        num_output_vars: Total number of output variables (masks + water contents + radii).
        num_mask_vars: Number of mask variables (any, ice, liquid, rain).
        num_wc_vars: Number of water content variables (IWC, LWC, RWC).
        num_radii_vars: Number of effective radii variables (ice, liquid).
        water_content_scale: Scale factor for water content values.
        dropout_rate: Dropout rate for regularization.
        max_stochastic_depth: Maximum stochastic depth drop rate.
        convnext_kernel: Kernel size for ConvNeXt blocks.
        encoder_dims: Channel dimensions for each encoder stage.
        decoder_dim: Channel dimension for the decoder.
        stem_dim: Channel dimension for satellite stems.
        patch_size: Spatial patch size in pixels.
        input_resolution_km: Input spatial resolution in km.
    """

    num_vertical_levels: int = 80
    vertical_spacing_km: float = 0.25
    altitude_min_km: float = -0.125
    altitude_max_km: float = 19.875
    num_output_vars: int = 9
    num_mask_vars: int = 4
    num_wc_vars: int = 3
    num_radii_vars: int = 2
    water_content_scale: float = 5e-5
    dropout_rate: float = 0.125
    max_stochastic_depth: float = 0.25
    convnext_kernel: int = 5
    encoder_dims: tuple[int, ...] = (64, 128, 256)
    decoder_dim: int = 256
    stem_dim: int = 64
    patch_size: int = 64
    input_resolution_km: float = 2.0

    @property
    def altitude_levels(self) -> npt.NDArray[np.float64]:
        """Return altitude levels from altitude_min_km to altitude_max_km.

        Returns:
            Array of shape (num_vertical_levels,) with altitude values in km.
        """
        return np.linspace(
            self.altitude_min_km, self.altitude_max_km, self.num_vertical_levels
        )


@dataclass(frozen=True)
class C3DIRSatelliteConfig:
    """Configuration for a single satellite sensor.

    Attributes:
        name: Satellite sensor identifier.
        num_channels: Number of spectral channels.
        channel_wavelengths_um: Tuple of channel wavelengths in micrometers.
    """

    name: str
    num_channels: int
    channel_wavelengths_um: tuple[float, ...]


@dataclass(frozen=True)
class C3DIRTrainingConfig:
    """Training hyperparameters for C3DIR.

    Attributes:
        lr: Peak learning rate.
        min_lr: Minimum learning rate for cosine schedule.
        weight_decay: Weight decay for AdamW optimizer.
        total_steps: Total number of training steps.
        batch_size: Training batch size.
        gamma_mask: Weight for mask loss term.
        lambda_weight: Weight for water content / radii loss term.
    """

    lr: float = 1e-3
    min_lr: float = 1e-6
    weight_decay: float = 0.1
    total_steps: int = 200_000
    batch_size: int = 1024
    gamma_mask: float = 1.0
    lambda_weight: float = 0.25


@dataclass(frozen=True)
class GFSInputConfig:
    """Configuration for GFS (Global Forecast System) input data.

    Attributes:
        num_pressure_levels: Number of pressure levels.
        pressure_levels_hpa: Tuple of pressure levels in hPa.
        vars_per_level: Number of variables per pressure level (temperature, relative_humidity).
        surface_vars: Number of surface variables (surface_pressure, surface_temp,
            tropopause_pressure, surface_elevation).
    """

    num_pressure_levels: int = 10
    pressure_levels_hpa: tuple[float, ...] = (
        1000.0, 900.0, 800.0, 700.0, 600.0, 500.0, 400.0, 300.0, 200.0, 100.0
    )
    vars_per_level: int = 2
    surface_vars: int = 4

    @property
    def total_channels(self) -> int:
        """Total number of GFS input channels.

        Returns:
            num_pressure_levels * vars_per_level + surface_vars.
        """
        return self.num_pressure_levels * self.vars_per_level + self.surface_vars


# --- Predefined satellite configurations --- #

_ABI_WAVELENGTHS_UM: tuple[float, ...] = (
    0.47, 0.64, 0.86, 1.37, 1.61, 2.24, 3.9, 6.2, 6.9, 7.3,
    8.4, 9.6, 10.3, 11.2, 12.3, 13.3,
)
"""ABI channel wavelengths shared by GOES-16, GOES-18, and GOES-19."""

GOES_16_CONFIG = C3DIRSatelliteConfig(
    name="GOES-16",
    num_channels=16,
    channel_wavelengths_um=_ABI_WAVELENGTHS_UM,
)

GOES_18_CONFIG = C3DIRSatelliteConfig(
    name="GOES-18",
    num_channels=16,
    channel_wavelengths_um=_ABI_WAVELENGTHS_UM,
)

GOES_19_CONFIG = C3DIRSatelliteConfig(
    name="GOES-19",
    num_channels=16,
    channel_wavelengths_um=_ABI_WAVELENGTHS_UM,
)

SEVIRI_CONFIG = C3DIRSatelliteConfig(
    name="SEVIRI",
    num_channels=11,
    channel_wavelengths_um=(
        0.635, 0.81, 1.64, 3.92, 6.25, 7.35, 8.7, 9.66, 10.8, 12.0, 13.4,
    ),
)

HIMAWARI_9_CONFIG = C3DIRSatelliteConfig(
    name="Himawari-9",
    num_channels=16,
    channel_wavelengths_um=(
        0.47, 0.51, 0.64, 0.86, 1.6, 2.3, 3.9, 6.2, 6.9, 7.3,
        8.6, 9.6, 10.4, 11.2, 12.4, 13.3,
    ),
)
