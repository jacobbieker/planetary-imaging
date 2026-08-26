"""Configuration dataclass for stereo wind retrieval pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChannelInfo:
    """Metadata for a single ABI spectral channel.

    Attributes:
        number: ABI channel number.
        wavelength_um: Central wavelength in micrometers.
        name: Human-readable channel name.
        typical_height_m: Typical cloud-top height for features seen in this channel, in meters.
    """

    number: int
    wavelength_um: float
    name: str
    typical_height_m: float


#: Default channels used for stereo wind retrieval, ordered by channel number.
DEFAULT_CHANNELS: tuple[ChannelInfo, ...] = (
    ChannelInfo(number=4, wavelength_um=1.378, name="cirrus", typical_height_m=12000.0),
    ChannelInfo(number=8, wavelength_um=6.185, name="upper_water_vapor", typical_height_m=10000.0),
    ChannelInfo(number=9, wavelength_um=6.95, name="mid_water_vapor", typical_height_m=7000.0),
    ChannelInfo(number=10, wavelength_um=7.34, name="lower_water_vapor", typical_height_m=5000.0),
    ChannelInfo(number=12, wavelength_um=9.61, name="ozone", typical_height_m=3000.0),
    ChannelInfo(number=14, wavelength_um=11.2, name="longwave_ir", typical_height_m=1000.0),
)


@dataclass(frozen=True)
class StereoWindConfig:
    """Frozen configuration for the dense stereo wind retrieval pipeline.

    Attributes:
        primary_satellite_name: Name of the primary GOES satellite (e.g. ``"GOES-16"``).
        primary_satellite_longitude: Sub-satellite longitude of the primary satellite in degrees.
        secondary_satellite_name: Name of the secondary GOES satellite (e.g. ``"GOES-18"``).
        secondary_satellite_longitude: Sub-satellite longitude of the secondary satellite in degrees.
        channels: Tuple of channel metadata used for retrieval.
        temporal_cadence_seconds: Temporal cadence between consecutive frames in seconds.
        n_primary_frames: Number of primary-satellite frames in the temporal triplet.
        n_secondary_frames: Number of secondary-satellite frames in the temporal pair.
        scan_mode: ABI scan mode identifier (e.g. ``"F"`` for full-disk).
        raft_model_variant: RAFT model size variant.
        raft_weights: RAFT pretrained weights identifier.
        raft_tile_size: Tile size in pixels fed to RAFT.
        raft_num_iterations: Number of RAFT refinement iterations.
        qc_chi2_threshold: Chi-squared threshold for weighted-least-squares quality control.
        qc_min_height_m: Minimum valid retrieved height in meters.
        qc_max_height_m: Maximum valid retrieved height in meters.
        qc_max_wind_ms: Maximum valid wind speed in m/s.
        s3_bucket_l1b: S3 bucket name for Level-1b radiance data.
        s3_bucket_output: S3 bucket name for pipeline output products.
    """

    # Satellite configuration
    primary_satellite_name: str = "GOES-16"
    primary_satellite_longitude: float = -75.2
    secondary_satellite_name: str = "GOES-18"
    secondary_satellite_longitude: float = -137.2

    # Channel configuration
    channels: tuple[ChannelInfo, ...] = DEFAULT_CHANNELS

    # Temporal configuration
    temporal_cadence_seconds: int = 600
    n_primary_frames: int = 3
    n_secondary_frames: int = 2
    scan_mode: str = "F"

    # RAFT optical-flow parameters
    raft_model_variant: str = "large"
    raft_weights: str = "C_T_SKHT_V2"
    raft_tile_size: int = 512
    raft_num_iterations: int = 20

    # Quality-control thresholds
    qc_chi2_threshold: float = 11.345
    qc_min_height_m: float = -500.0
    qc_max_height_m: float = 20000.0
    qc_max_wind_ms: float = 150.0

    # S3 bucket names
    s3_bucket_l1b: str = "noaa-goes16"
    s3_bucket_output: str = "planetary-imaging-output"

    @property
    def channel_numbers(self) -> tuple[int, ...]:
        """Return sorted tuple of channel numbers."""
        return tuple(sorted(ch.number for ch in self.channels))

    @property
    def n_channels(self) -> int:
        """Return the number of configured channels."""
        return len(self.channels)
