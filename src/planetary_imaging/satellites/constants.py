"""Frozen dataclasses and constants for geostationary satellite configurations.

Defines the WGS84 ellipsoid, ABI channel metadata, geostationary satellite
parameters, and pre-configured channel sets for stereo wind retrieval and
IR analysis.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class WGS84:
    """WGS84 reference ellipsoid parameters.

    Attributes:
        semi_major_m: Semi-major axis (equatorial radius) in metres.
        semi_minor_m: Semi-minor axis (polar radius) in metres.
        flattening_inv: Inverse flattening (1/f).
    """

    semi_major_m: float = 6_378_137.0
    semi_minor_m: float = 6_356_752.31414
    flattening_inv: float = 298.2572221


@dataclass(frozen=True)
class ABIChannel:
    """Metadata for a single GOES ABI channel.

    Attributes:
        number: ABI channel number (1-16).
        wavelength_um: Central wavelength in micrometres.
        name: Human-readable channel name.
        is_emissive: True for infrared / thermal channels.
        typical_height_km: Typical height sensitivity in km.
        resolution_km: Spatial resolution at nadir in km.
    """

    number: int
    wavelength_um: float
    name: str
    is_emissive: bool
    typical_height_km: float
    resolution_km: float


@dataclass(frozen=True)
class GeoSatellite:
    """Configuration for a geostationary satellite.

    Attributes:
        name: Human-readable satellite name.
        subpoint_lon_deg: Sub-satellite longitude in degrees (negative = west).
        perspective_point_height_m: Height of the perspective point above the
            ellipsoid in metres.
        sweep_angle_axis: Sweep angle axis ('x' or 'y').
        s3_bucket: AWS S3 bucket name for data access.
        noaa_id: NOAA satellite identifier number.
    """

    name: str
    subpoint_lon_deg: float
    perspective_point_height_m: float = 35_786_023.0
    sweep_angle_axis: str = "x"
    s3_bucket: str = ""
    noaa_id: int = 0


class SatelliteId(enum.Enum):
    """Enumeration of supported geostationary satellites."""

    GOES_19 = "goes_19"
    GOES_18 = "goes_18"
    METEOSAT_12 = "meteosat_12"
    GK2A = "gk2a"


# --- Concrete satellite instances ---

GOES_19: Final[GeoSatellite] = GeoSatellite(
    name="GOES-19",
    subpoint_lon_deg=-75.2,
    s3_bucket="noaa-goes19",
    noaa_id=19,
)

GOES_18: Final[GeoSatellite] = GeoSatellite(
    name="GOES-18",
    subpoint_lon_deg=-137.2,
    s3_bucket="noaa-goes18",
    noaa_id=18,
)

METEOSAT_12: Final[GeoSatellite] = GeoSatellite(
    name="Meteosat-12",
    subpoint_lon_deg=0.0,
    sweep_angle_axis="y",
    s3_bucket="",
    noaa_id=0,
)

GK2A: Final[GeoSatellite] = GeoSatellite(
    name="GK-2A",
    subpoint_lon_deg=128.2,
    sweep_angle_axis="y",
    s3_bucket="",
    noaa_id=0,
)

SATELLITE_REGISTRY: Final[dict[SatelliteId, GeoSatellite]] = {
    SatelliteId.GOES_19: GOES_19,
    SatelliteId.GOES_18: GOES_18,
    SatelliteId.METEOSAT_12: METEOSAT_12,
    SatelliteId.GK2A: GK2A,
}

# --- Default WGS84 ellipsoid instance ---

WGS84_DEFAULT: Final[WGS84] = WGS84()

# --- ABI channel definitions ---

_C04: Final[ABIChannel] = ABIChannel(
    number=4, wavelength_um=1.38, name="C04",
    is_emissive=False, typical_height_km=7.4, resolution_km=2.0,
)

_C07: Final[ABIChannel] = ABIChannel(
    number=7, wavelength_um=3.9, name="C07",
    is_emissive=True, typical_height_km=0.0, resolution_km=2.0,
)

_C08: Final[ABIChannel] = ABIChannel(
    number=8, wavelength_um=6.2, name="C08",
    is_emissive=True, typical_height_km=10.1, resolution_km=2.0,
)

_C09: Final[ABIChannel] = ABIChannel(
    number=9, wavelength_um=6.9, name="C09",
    is_emissive=True, typical_height_km=9.1, resolution_km=2.0,
)

_C10: Final[ABIChannel] = ABIChannel(
    number=10, wavelength_um=7.3, name="C10",
    is_emissive=True, typical_height_km=7.8, resolution_km=2.0,
)

_C11: Final[ABIChannel] = ABIChannel(
    number=11, wavelength_um=8.4, name="C11",
    is_emissive=True, typical_height_km=0.0, resolution_km=2.0,
)

_C12: Final[ABIChannel] = ABIChannel(
    number=12, wavelength_um=9.6, name="C12",
    is_emissive=True, typical_height_km=0.0, resolution_km=2.0,
)

_C13: Final[ABIChannel] = ABIChannel(
    number=13, wavelength_um=10.3, name="C13",
    is_emissive=True, typical_height_km=0.0, resolution_km=2.0,
)

_C14: Final[ABIChannel] = ABIChannel(
    number=14, wavelength_um=11.2, name="C14",
    is_emissive=True, typical_height_km=0.0, resolution_km=2.0,
)

_C15: Final[ABIChannel] = ABIChannel(
    number=15, wavelength_um=12.3, name="C15",
    is_emissive=True, typical_height_km=0.0, resolution_km=2.0,
)

_C16: Final[ABIChannel] = ABIChannel(
    number=16, wavelength_um=13.3, name="C16",
    is_emissive=True, typical_height_km=0.0, resolution_km=2.0,
)

# Stereo wind channel variants (3 km resolution)
_C14_STEREO: Final[ABIChannel] = ABIChannel(
    number=14, wavelength_um=11.2, name="C14",
    is_emissive=True, typical_height_km=0.0, resolution_km=3.0,
)

_C12_STEREO: Final[ABIChannel] = ABIChannel(
    number=12, wavelength_um=9.6, name="C12",
    is_emissive=True, typical_height_km=0.0, resolution_km=3.0,
)

_C10_STEREO: Final[ABIChannel] = ABIChannel(
    number=10, wavelength_um=7.3, name="C10",
    is_emissive=True, typical_height_km=7.8, resolution_km=3.0,
)

_C09_STEREO: Final[ABIChannel] = ABIChannel(
    number=9, wavelength_um=6.9, name="C09",
    is_emissive=True, typical_height_km=9.1, resolution_km=3.0,
)

_C08_STEREO: Final[ABIChannel] = ABIChannel(
    number=8, wavelength_um=6.2, name="C08",
    is_emissive=True, typical_height_km=10.1, resolution_km=3.0,
)

_C04_STEREO: Final[ABIChannel] = ABIChannel(
    number=4, wavelength_um=1.38, name="C04",
    is_emissive=False, typical_height_km=7.4, resolution_km=3.0,
)

# --- Channel groupings ---

STEREO_WIND_CHANNELS: Final[tuple[ABIChannel, ...]] = (
    _C14_STEREO, _C12_STEREO, _C10_STEREO,
    _C09_STEREO, _C08_STEREO, _C04_STEREO,
)
"""Six ABI channels used for stereo wind retrieval (3 km resolution)."""

ABI_IR_CHANNELS: Final[tuple[ABIChannel, ...]] = (
    _C07, _C08, _C09, _C10, _C11, _C12, _C13, _C14, _C15, _C16,
)
"""Ten ABI IR channels C07-C16 (3.9-13.3 um, all emissive)."""
