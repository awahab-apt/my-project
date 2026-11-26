"""Open-Meteo weather client: historical archive + live forecast.

Both endpoints are public and key-free. The client caches raw responses on disk
so downstream runs are deterministic and the network is touched exactly once
per (location, date-range) combination.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import AgroRegion
from ..utils import get_logger
from .sources import OPEN_METEO_ARCHIVE, OPEN_METEO_FORECAST, fetch_json

log = get_logger("adr.data.weather")

DAILY_ARCHIVE_VARS = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "apparent_temperature_max", "apparent_temperature_min",
    "precipitation_sum", "rain_sum", "snowfall_sum",
    "relative_humidity_2m_mean", "relative_humidity_2m_max", "relative_humidity_2m_min",
    "dew_point_2m_mean", "sunshine_duration", "wind_speed_10m_max", "wind_gusts_10m_max",
    "et0_fao_evapotranspiration", "vapour_pressure_deficit_max", "cloud_cover_mean",
    "uv_index_max",
]
DAILY_FORECAST_VARS = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "apparent_temperature_max", "precipitation_sum", "rain_sum",
    "relative_humidity_2m_mean", "relative_humidity_2m_max",
    "dew_point_2m_mean", "sunshine_duration", "wind_speed_10m_max",
    "et0_fao_evapotranspiration", "vapour_pressure_deficit_max", "cloud_cover_mean",
]


def _cache_path(cache_dir: Path, region: str, kind: str, start: str, end: str) -> Path:
    return cache_dir / f"{kind}_{region}_{start}_{end}.json"


def _to_frame(payload: dict[str, Any], region: AgroRegion) -> pd.DataFrame:
    daily = payload.get("daily")
    if not daily:
        raise ValueError("Open-Meteo response contained no daily block")
    frame = pd.DataFrame({k: v for k, v in daily.items() if k != "time"})
    frame.insert(0, "date", pd.to_datetime(daily["time"]))
    # The API exposes vapour-pressure deficit only in its max form.
    if "vapour_pressure_deficit_max" in frame.columns:
        frame["vapour_pressure_deficit"] = frame["vapour_pressure_deficit_max"]
    frame["region"] = region.name
    frame["country"] = region.country
    frame["latitude"] = payload.get("latitude", region.latitude)
    frame["longitude"] = payload.get("longitude", region.longitude)
    return frame


def fetch_archive(
    region: AgroRegion,
    start: str,
    end: str,
    cache_dir: str | Path,
    variables: list[str] | None = None,
) -> pd.DataFrame:
    """Daily historical weather for one region (cached on disk)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = _cache_path(cache_dir, region.name, "archive", start, end)
    if cp.exists():
        return _to_frame(json.loads(cp.read_text()), region)
    params = {
        "latitude": region.latitude,
        "longitude": region.longitude,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(variables or DAILY_ARCHIVE_VARS),
        "timezone": region.timezone,
    }
    log.info("Fetching archive weather %s (%s → %s)", region.name, start, end)
    payload = fetch_json(OPEN_METEO_ARCHIVE, params)
    cp.write_text(json.dumps(payload))
    return _to_frame(payload, region)


def fetch_forecast(
    region: AgroRegion,
    days: int = 14,
    cache_dir: str | Path | None = None,
    variables: list[str] | None = None,
) -> pd.DataFrame:
    """Live forward-looking forecast for one region."""
    params = {
        "latitude": region.latitude,
        "longitude": region.longitude,
        "daily": ",".join(variables or DAILY_FORECAST_VARS),
        "forecast_days": days,
        "timezone": region.timezone,
    }
    log.info("Fetching %s-day forecast for %s", days, region.name)
    payload = fetch_json(OPEN_METEO_FORECAST, params)
    if cache_dir:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cp = cache_dir / f"forecast_{region.name}_{days}d.json"
        cp.write_text(json.dumps(payload))
    return _to_frame(payload, region)


def fetch_all_regions(
    regions: list[AgroRegion],
    start: str,
    end: str,
    cache_dir: str | Path,
) -> pd.DataFrame:
    frames = [fetch_archive(r, start, end, cache_dir) for r in regions]
    df = pd.concat(frames, ignore_index=True)
    log.info("Archive weather assembled: %d rows, %d regions", len(df), df["region"].nunique())
    return df


def fetch_all_forecasts(
    regions: list[AgroRegion],
    days: int = 14,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    frames = [fetch_forecast(r, days=days, cache_dir=cache_dir) for r in regions]
    df = pd.concat(frames, ignore_index=True)
    log.info("Forecasts assembled: %d rows, %d regions", len(df), df["region"].nunique())
    return df


def engineer_climate_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Build weekly climate features from the daily archive.

    Features are the standard agronomy toolkit: thermal time (GDD), leaf-wetness
    proxies, humidity and precipitation accumulation windows, and vapour-pressure
    deficit. Windows are trailing and causally safe (no future leakage) because
    each row is computed only from data at or before that date.
    """
    df = daily.sort_values(["region", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])

    for col in ("temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
                "precipitation_sum", "rain_sum", "relative_humidity_2m_mean",
                "relative_humidity_2m_max", "dew_point_2m_mean", "sunshine_duration",
                "vapour_pressure_deficit", "et0_fao_evapotranspiration",
                "wind_speed_10m_max"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "relative_humidity_2m_mean" not in df.columns:
        df["relative_humidity_2m_mean"] = np.nan
    if "precipitation_sum" not in df.columns:
        df["precipitation_sum"] = np.nan
    if "temperature_2m_mean" not in df.columns:
        df["temperature_2m_mean"] = df.get("temperature_2m_max", np.nan)

    df["temp_mean"] = df["temperature_2m_mean"]
    df["temp_range"] = df["temperature_2m_max"] - df["temperature_2m_min"]
    # Growing Degree Days, base 10 °C — proxy for crop phenological progress.
    df["gdd_10"] = ((df["temperature_2m_mean"] - 10.0).clip(lower=0.0)).fillna(0.0)
    # Leaf wetness proxy: humid days inside the pathogen's active thermal band.
    df["wet_hours_proxy"] = (
        (df["relative_humidity_2m_mean"] >= 85)
        & (df["temperature_2m_mean"].between(10, 30))
    ).astype(float)

    grp = df.groupby("region", sort=False)
    windows = [7, 14, 30]
    for w in windows:
        g = df.groupby("region", sort=False)
        df[f"tmean_{w}d"] = g["temp_mean"].transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).mean())
        df[f"tmax_{w}d"] = g["temperature_2m_max"].transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).max())
        df[f"rh_{w}d"] = g["relative_humidity_2m_mean"].transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).mean())
        df[f"prcp_{w}d"] = g["precipitation_sum"].transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).sum())
        df[f"wetdays_{w}d"] = g["wet_hours_proxy"].transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).sum())
        df[f"gdd_{w}d"] = g["gdd_10"].transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).sum())
        df[f"vpd_{w}d"] = g["vapour_pressure_deficit"].transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).mean())
        df[f"et0_{w}d"] = g["et0_fao_evapotranspiration"].transform(lambda s: s.rolling(w, min_periods=max(2, w // 2)).sum())

    df["wet_run"] = (
        df.assign(_w=df["wet_hours_proxy"])
        .groupby("region", sort=False)["_w"]
        .transform(lambda s: s.rolling(10, min_periods=1).sum())
    )
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["iso_week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.dayofweek, unit="D")
    return df.reset_index(drop=True)
