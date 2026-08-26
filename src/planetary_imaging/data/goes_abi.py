"""GOES ABI data loading from AWS S3.

Provides utilities to construct S3 paths, find nearest files, and load
ABI L1b radiance data as xarray Datasets.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import fsspec
import xarray as xr

if TYPE_CHECKING:
    from planetary_imaging.satellites.constants import ABIChannel, GeoSatellite


def build_s3_path(
    satellite: GeoSatellite,
    channel: ABIChannel,
    time: dt.datetime,
    scan_mode: str = "F",
    product: str = "ABI-L1b-Rad",
) -> str:
    """Build an S3 path for a GOES ABI file.

    Constructs the S3 URI following NOAA's naming convention:
    ``s3://<bucket>/<product><mode>/<year>/<day_of_year>/<hour>/...``

    Args:
        satellite: Geostationary satellite configuration.
        channel: ABI channel metadata.
        time: Observation time.
        scan_mode: Scan mode letter ('F' for full disk, 'C' for CONUS,
            'M' for mesoscale).
        product: ABI product identifier.

    Returns:
        S3 URI prefix for the given parameters.
    """
    mode_str = "M6"
    day_of_year = time.timetuple().tm_yday
    channel_str = f"C{channel.number:02d}"

    prefix = (
        f"s3://{satellite.s3_bucket}/{product}{scan_mode}/"
        f"{time.year}/{day_of_year:03d}/{time.hour:02d}/"
        f"OR_{product}{scan_mode}-{mode_str}{channel_str}_G{satellite.noaa_id}"
    )
    return prefix


def find_nearest_file(
    satellite: GeoSatellite,
    channel: ABIChannel,
    target_time: dt.datetime,
    scan_mode: str = "F",
    max_delta: dt.timedelta = dt.timedelta(minutes=15),
) -> str:
    """Find the nearest ABI file to a target time on S3.

    Searches the S3 bucket for files matching the satellite, channel, and
    scan mode, then returns the one closest in time to ``target_time``.

    Args:
        satellite: Geostationary satellite configuration.
        channel: ABI channel metadata.
        target_time: Target observation time.
        scan_mode: Scan mode letter.
        max_delta: Maximum allowed time difference from target_time.

    Returns:
        Full S3 URI of the nearest file.

    Raises:
        FileNotFoundError: If no file is found within max_delta of target_time.
    """
    prefix = build_s3_path(satellite, channel, target_time, scan_mode)

    fs = fsspec.filesystem("s3", anon=True)
    # List files matching the prefix pattern in the hour directory
    hour_dir = "/".join(prefix.split("/")[:-1])
    s3_hour_dir = hour_dir.removeprefix("s3://")
    files = fs.ls(s3_hour_dir, detail=False)

    if not files:
        msg = f"No files found at {hour_dir}"
        raise FileNotFoundError(msg)

    # Filter to matching channel and parse timestamps
    channel_str = f"C{channel.number:02d}"
    matching: list[tuple[dt.timedelta, str]] = []

    for fpath in files:
        if channel_str not in fpath:
            continue
        # Extract start time from filename: _sYYYYDDDHHMMSSs
        parts = fpath.split("_s")
        if len(parts) < 2:
            continue
        time_str = parts[1][:13]  # YYYYDDDHHMMSSs
        try:
            file_time = dt.datetime.strptime(time_str, "%Y%j%H%M%S").replace(
                tzinfo=dt.timezone.utc
            )
        except ValueError:
            continue
        delta = abs(file_time - target_time.replace(tzinfo=dt.timezone.utc))
        if delta <= max_delta:
            matching.append((delta, f"s3://{fpath}"))

    if not matching:
        msg = (
            f"No {channel_str} files found within {max_delta} of "
            f"{target_time} at {hour_dir}"
        )
        raise FileNotFoundError(msg)

    matching.sort(key=lambda item: item[0])
    return matching[0][1]


def load_abi_l1b(
    s3_uri: str,
    engine: str = "h5netcdf",
) -> xr.Dataset:
    """Load an ABI L1b radiance file from S3 as an xarray Dataset.

    Args:
        s3_uri: Full S3 URI to the NetCDF4 file.
        engine: xarray backend engine to use.

    Returns:
        xarray Dataset containing ABI L1b radiance data and metadata.
    """
    fs = fsspec.filesystem("s3", anon=True)
    s3_path = s3_uri.removeprefix("s3://")
    with fs.open(s3_path, "rb") as f:
        ds = xr.open_dataset(f, engine=engine)
        ds.load()
    return ds


def load_temporal_sequence(
    satellite: GeoSatellite,
    channel: ABIChannel,
    center_time: dt.datetime,
    n_before: int,
    n_after: int,
    cadence: dt.timedelta,
    scan_mode: str = "F",
) -> list[xr.Dataset]:
    """Load a temporal sequence of ABI datasets centred on a given time.

    Args:
        satellite: Geostationary satellite configuration.
        channel: ABI channel metadata.
        center_time: Centre time of the sequence.
        n_before: Number of timesteps before center_time.
        n_after: Number of timesteps after center_time.
        cadence: Time spacing between consecutive frames.
        scan_mode: Scan mode letter.

    Returns:
        List of xarray Datasets ordered chronologically.
    """
    datasets: list[xr.Dataset] = []
    for i in range(-n_before, n_after + 1):
        target = center_time + i * cadence
        try:
            uri = find_nearest_file(satellite, channel, target, scan_mode)
            ds = load_abi_l1b(uri)
            datasets.append(ds)
        except FileNotFoundError:
            continue
    return datasets
