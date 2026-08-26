"""Configuration dataclasses for the GOES-East nowcasting system.

Defines model architecture, training, and preprocessing configurations
following the approach described in arXiv:2608.20540.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class NowcastCrossFormerConfig:
    """Configuration for the CrossFormer backbone architecture.

    Attributes:
        stage_dims: Hidden dimensions at each stage.
        blocks_per_stage: Number of transformer blocks at each stage.
        heads_per_stage: Number of attention heads at each stage.
        group_size: Window/group size for local attention.
        lda_intervals: Long-distance attention intervals per stage.
        mlp_ratio: Expansion ratio for the MLP in each block.
        drop_path_rate: Stochastic depth drop-path rate.
    """

    stage_dims: tuple[int, ...] = (256, 512, 1024, 2048)
    blocks_per_stage: tuple[int, ...] = (2, 2, 18, 2)
    heads_per_stage: tuple[int, ...] = (8, 16, 32, 64)
    group_size: int = 7
    lda_intervals: tuple[int, ...] = (8, 4, 2, 1)
    mlp_ratio: float = 4.0
    drop_path_rate: float = 0.3


@dataclass(frozen=True)
class NowcastModelConfig:
    """Configuration for the nowcast model inputs and domain.

    Attributes:
        num_abi_channels: Number of ABI spectral channels used.
        abi_bands: Tuple of ABI band numbers used as input.
        num_static_channels: Number of static input channels (e.g. topography, land mask).
        era5_levels: Number of ERA5 pressure levels.
        era5_vars_per_level: Number of ERA5 variables at each pressure level.
        era5_surface_vars: Number of ERA5 surface variables.
        domain_lat_min: Southern boundary of the domain in degrees.
        domain_lat_max: Northern boundary of the domain in degrees.
        domain_lon_min: Western boundary of the domain in degrees.
        domain_lon_max: Eastern boundary of the domain in degrees.
        resolution_deg: Grid resolution in degrees.
        forecast_dt_minutes: Time step between forecast frames in minutes.
        max_lead_hours: Maximum forecast lead time in hours.
    """

    num_abi_channels: int = 6
    abi_bands: tuple[int, ...] = (4, 7, 8, 9, 10, 13)
    num_static_channels: int = 3
    era5_levels: int = 11
    era5_vars_per_level: int = 4
    era5_surface_vars: int = 4
    domain_lat_min: float = -50.0
    domain_lat_max: float = 50.0
    domain_lon_min: float = -121.0
    domain_lon_max: float = -29.0
    resolution_deg: float = 0.1
    forecast_dt_minutes: int = 10
    max_lead_hours: int = 6

    @property
    def num_era5_channels(self) -> int:
        """Total number of ERA5 input channels (level vars + surface vars)."""
        return self.era5_levels * self.era5_vars_per_level + self.era5_surface_vars

    @property
    def grid_height(self) -> int:
        """Number of grid points along the latitude axis."""
        return round((self.domain_lat_max - self.domain_lat_min) / self.resolution_deg) + 1

    @property
    def grid_width(self) -> int:
        """Number of grid points along the longitude axis."""
        return round((self.domain_lon_max - self.domain_lon_min) / self.resolution_deg) + 1

    @property
    def max_forecast_steps(self) -> int:
        """Maximum number of forecast steps."""
        return math.floor(self.max_lead_hours * 60 / self.forecast_dt_minutes)


@dataclass(frozen=True)
class NowcastTrainingConfig:
    """Configuration for training the nowcast model.

    Attributes:
        learning_rate: Initial learning rate.
        batch_size: Training batch size.
        epochs: Total number of training epochs.
        cosine_t_max: Period for cosine annealing schedule.
        cosine_eta_min: Minimum learning rate for cosine annealing.
        grad_clip: Maximum gradient norm for clipping.
        missing_threshold: Fraction of missing data above which a sample is skipped.
    """

    learning_rate: float = 1e-4
    batch_size: int = 128
    epochs: int = 45
    cosine_t_max: int = 45
    cosine_eta_min: float = 1e-6
    grad_clip: float = 1.0
    missing_threshold: float = 0.25


class NowcastVariant(str, enum.Enum):
    """Variant of the nowcast model.

    Attributes:
        DOP: Standard direct-output prediction variant.
        DOP_PLUS: Enhanced direct-output prediction variant with additional features.
    """

    DOP = "dop"
    DOP_PLUS = "dop+"


@dataclass(frozen=True)
class NowcastConfig:
    """Top-level configuration combining all nowcasting sub-configs.

    Attributes:
        variant: The model variant to use.
        crossformer: Configuration for the CrossFormer backbone.
        model: Configuration for model inputs and domain.
        training: Configuration for training hyperparameters.
    """

    variant: NowcastVariant = NowcastVariant.DOP
    crossformer: NowcastCrossFormerConfig = field(default_factory=NowcastCrossFormerConfig)
    model: NowcastModelConfig = field(default_factory=NowcastModelConfig)
    training: NowcastTrainingConfig = field(default_factory=NowcastTrainingConfig)
