"""Pipeline orchestration for dense stereo wind retrieval from GOES satellite pairs.

This module provides the top-level functions that compose data loading,
optical-flow estimation, stereo geometry, and quality control into a
complete wind retrieval pipeline.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import xarray as xr
from loguru import logger as log

from planetary_imaging.motion_vectors.config import StereoWindConfig


def retrieve_single_channel(
    channel_number: int,
    center_time: dt.datetime,
    config: StereoWindConfig,
) -> dict[str, Any]:
    """Run stereo wind retrieval for a single ABI channel.

    The pipeline steps are:
      1. Load a temporal triplet from the primary satellite and a pair from
         the secondary satellite.
      2. Pre-process the radiance images (normalisation, NaN handling).
      3. Remap the secondary images into the primary satellite's fixed-grid
         coordinate system.
      4. Run RAFT optical flow on the four image pairs (three primary
         temporal pairs and one cross-satellite pair).
      5. Convert pixel displacements to scan-angle displacements.
      6. Solve the weighted-least-squares stereo system for height and wind.

    Args:
        channel_number: ABI channel number (e.g. 14).
        center_time: Centre time of the temporal window.
        config: Pipeline configuration.

    Returns:
        Dictionary containing ``"height"``, ``"u_wind"``, ``"v_wind"``,
        ``"chi2"``, ``"lat"``, ``"lon"`` arrays and ``"channel_number"``.
    """
    from planetary_imaging import data  # type: ignore[attr-defined]  # noqa: PLC0415
    from planetary_imaging import optical_flow  # type: ignore[attr-defined]  # noqa: PLC0415
    from planetary_imaging import stereo  # type: ignore[attr-defined]  # noqa: PLC0415

    log.info(
        "Starting retrieval for channel {channel} at {time}",
        channel=channel_number,
        time=center_time.isoformat(),
    )

    # Step 1: Load imagery
    primary_frames = data.load_primary_triplet(
        channel_number=channel_number,
        center_time=center_time,
        n_frames=config.n_primary_frames,
        cadence_seconds=config.temporal_cadence_seconds,
        satellite_name=config.primary_satellite_name,
        scan_mode=config.scan_mode,
        s3_bucket=config.s3_bucket_l1b,
    )
    secondary_frames = data.load_secondary_pair(
        channel_number=channel_number,
        center_time=center_time,
        n_frames=config.n_secondary_frames,
        cadence_seconds=config.temporal_cadence_seconds,
        satellite_name=config.secondary_satellite_name,
        scan_mode=config.scan_mode,
        s3_bucket=config.s3_bucket_l1b,
    )

    # Step 2: Pre-process
    primary_frames = [data.preprocess(f) for f in primary_frames]
    secondary_frames = [data.preprocess(f) for f in secondary_frames]

    # Step 3: Remap secondary into primary fixed-grid
    secondary_frames = [
        data.remap_to_primary(
            frame=f,
            primary_longitude=config.primary_satellite_longitude,
            secondary_longitude=config.secondary_satellite_longitude,
        )
        for f in secondary_frames
    ]

    # Step 4: Run RAFT optical flow on 4 pairs
    # Primary temporal pairs: (t0, t1), (t1, t2), (t0, t2)
    # Cross-satellite pair: (primary_t1, secondary_t0)
    flow_pairs = [
        (primary_frames[0], primary_frames[1]),
        (primary_frames[1], primary_frames[2]),
        (primary_frames[0], primary_frames[2]),
        (primary_frames[1], secondary_frames[0]),
    ]
    flows = [
        optical_flow.run_raft(
            img_a=pair[0],
            img_b=pair[1],
            model_variant=config.raft_model_variant,
            weights=config.raft_weights,
            tile_size=config.raft_tile_size,
            num_iterations=config.raft_num_iterations,
        )
        for pair in flow_pairs
    ]

    # Step 5: Convert pixel displacements to scan-angle displacements
    scan_angle_flows = [
        stereo.pixel_to_scan_angle(flow, primary_frames[0]) for flow in flows
    ]

    # Step 6: Solve weighted-least-squares stereo system
    result = stereo.solve_wls(
        scan_angle_flows=scan_angle_flows,
        primary_longitude=config.primary_satellite_longitude,
        secondary_longitude=config.secondary_satellite_longitude,
        cadence_seconds=config.temporal_cadence_seconds,
    )

    lat, lon = data.get_lat_lon(primary_frames[0])

    log.info("Completed retrieval for channel {channel}", channel=channel_number)

    return {
        "height": result["height"],
        "u_wind": result["u_wind"],
        "v_wind": result["v_wind"],
        "chi2": result["chi2"],
        "lat": lat,
        "lon": lon,
        "channel_number": channel_number,
    }


def retrieve_all_channels(
    center_time: dt.datetime,
    config: StereoWindConfig | None = None,
) -> dict[int, dict[str, Any]]:
    """Run stereo wind retrieval for all configured channels.

    Args:
        center_time: Centre time of the temporal window.
        config: Pipeline configuration. Uses defaults if *None*.

    Returns:
        Mapping from channel number to the per-channel result dictionary
        returned by :func:`retrieve_single_channel`.
    """
    if config is None:
        config = StereoWindConfig()

    results: dict[int, dict[str, Any]] = {}
    for ch_num in config.channel_numbers:
        log.info("Processing channel {channel}", channel=ch_num)
        results[ch_num] = retrieve_single_channel(ch_num, center_time, config)

    return results


def results_to_dataset(
    results: dict[int, dict[str, Any]],
    center_time: dt.datetime,
    config: StereoWindConfig | None = None,
) -> xr.Dataset:
    """Convert per-channel result dictionaries into a CF-compliant xarray Dataset.

    The returned dataset has dimensions ``(channel, y, x)`` and contains
    the following data variables with CF-standard attributes:

    - ``height`` -- retrieved cloud-top height in metres
    - ``u_wind`` -- eastward wind component in m/s
    - ``v_wind`` -- northward wind component in m/s
    - ``wind_speed`` -- scalar wind speed in m/s (derived)
    - ``wind_direction`` -- meteorological wind direction in degrees
    - ``chi2`` -- weighted-least-squares chi-squared statistic
    - ``quality_flag`` -- integer QC flag (0 = good, 1 = suspect, 2 = bad)
    - ``latitude`` -- latitude in degrees north
    - ``longitude`` -- longitude in degrees east

    Args:
        results: Mapping from channel number to result dicts.
        center_time: Centre time of the retrieval window.
        config: Pipeline configuration. Uses defaults if *None*.

    Returns:
        CF-compliant :class:`xarray.Dataset`.
    """
    if config is None:
        config = StereoWindConfig()

    channel_numbers = sorted(results.keys())
    first_result = results[channel_numbers[0]]
    ny, nx = np.asarray(first_result["height"]).shape

    # Allocate arrays
    n_ch = len(channel_numbers)
    height = np.empty((n_ch, ny, nx), dtype=np.float32)
    u_wind = np.empty((n_ch, ny, nx), dtype=np.float32)
    v_wind = np.empty((n_ch, ny, nx), dtype=np.float32)
    chi2 = np.empty((n_ch, ny, nx), dtype=np.float32)
    lat = np.empty((n_ch, ny, nx), dtype=np.float32)
    lon = np.empty((n_ch, ny, nx), dtype=np.float32)

    for i, ch_num in enumerate(channel_numbers):
        r = results[ch_num]
        height[i] = np.asarray(r["height"], dtype=np.float32)
        u_wind[i] = np.asarray(r["u_wind"], dtype=np.float32)
        v_wind[i] = np.asarray(r["v_wind"], dtype=np.float32)
        chi2[i] = np.asarray(r["chi2"], dtype=np.float32)
        lat[i] = np.asarray(r["lat"], dtype=np.float32)
        lon[i] = np.asarray(r["lon"], dtype=np.float32)

    # Derived fields
    wind_speed = np.sqrt(u_wind**2 + v_wind**2)
    # Meteorological wind direction: direction wind is coming FROM, measured
    # clockwise from north.  atan2(-u, -v) gives the "from" direction.
    wind_direction = (np.degrees(np.arctan2(-u_wind, -v_wind)) + 360.0) % 360.0

    # Quality flag: 0=good, 1=suspect, 2=bad
    quality_flag = np.zeros((n_ch, ny, nx), dtype=np.int8)
    bad_mask = (
        (chi2 > config.qc_chi2_threshold)
        | (height < config.qc_min_height_m)
        | (height > config.qc_max_height_m)
        | (wind_speed > config.qc_max_wind_ms)
    )
    suspect_mask = chi2 > (config.qc_chi2_threshold * 0.5)
    quality_flag[suspect_mask & ~bad_mask] = 1
    quality_flag[bad_mask] = 2

    dims = ("channel", "y", "x")
    coords: dict[str, Any] = {
        "channel": ("channel", np.array(channel_numbers, dtype=np.int32)),
        "time": center_time,
    }

    ds = xr.Dataset(
        data_vars={
            "height": (dims, height, {
                "units": "m",
                "long_name": "retrieved cloud-top height",
                "standard_name": "cloud_top_altitude",
            }),
            "u_wind": (dims, u_wind, {
                "units": "m s-1",
                "long_name": "eastward wind component",
                "standard_name": "eastward_wind",
            }),
            "v_wind": (dims, v_wind, {
                "units": "m s-1",
                "long_name": "northward wind component",
                "standard_name": "northward_wind",
            }),
            "wind_speed": (dims, wind_speed, {
                "units": "m s-1",
                "long_name": "wind speed",
                "standard_name": "wind_speed",
            }),
            "wind_direction": (dims, wind_direction, {
                "units": "degree",
                "long_name": "wind direction",
                "standard_name": "wind_from_direction",
            }),
            "chi2": (dims, chi2, {
                "units": "1",
                "long_name": "weighted least squares chi-squared",
            }),
            "quality_flag": (dims, quality_flag, {
                "units": "1",
                "long_name": "quality control flag",
                "flag_values": np.array([0, 1, 2], dtype=np.int8),
                "flag_meanings": "good suspect bad",
            }),
            "latitude": (dims, lat, {
                "units": "degrees_north",
                "long_name": "latitude",
                "standard_name": "latitude",
            }),
            "longitude": (dims, lon, {
                "units": "degrees_east",
                "long_name": "longitude",
                "standard_name": "longitude",
            }),
        },
        coords=coords,
        attrs={
            "title": "Dense stereo wind retrieval",
            "Conventions": "CF-1.8",
            "institution": "planetary-imaging",
            "source": (
                f"{config.primary_satellite_name} and {config.secondary_satellite_name} "
                f"ABI stereo winds"
            ),
            "history": f"Retrieved at {center_time.isoformat()}",
            "primary_satellite": config.primary_satellite_name,
            "secondary_satellite": config.secondary_satellite_name,
        },
    )

    return ds


def save_to_zarr(
    ds: xr.Dataset,
    store_path: str,
    mode: str = "w",
) -> None:
    """Save a dataset to a Zarr store.

    Args:
        ds: Dataset to persist.
        store_path: Path or URL for the Zarr store.
        mode: Write mode (``"w"`` to overwrite, ``"a"`` to append).
    """
    ds.to_zarr(store_path, mode=mode)
    log.info("Saved dataset to {path}", path=store_path)
