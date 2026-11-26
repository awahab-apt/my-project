"""Stage 3 — climate hazard layer: archive scoring plus live forward alerts.

Runs three things:
  1. pulls the historical archive for every agro-region (real Open-Meteo data),
  2. scores the full 2015-2025 record so the seasonality of each region and
     disease pair is visible and checkable,
  3. pulls the *current* 14-day forecast, scores it, and emits forward-looking
     alerts — the operational output of the platform.

The forecast is evaluated on a concatenated frame (archive tail + forecast) so
the rolling windows have the history they need; only forecast-dated rows are
kept.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import Config, load_config
from ..data import quality as qc
from ..data.classes import CLASS_NAMES
from ..data.sources import Provenance
from ..data.store import Store
from ..data.weather import (
    engineer_climate_features,
    fetch_all_forecasts,
    fetch_all_regions,
)
from ..models.registry import ModelCard, save_model
from ..models.risk import (
    CROP_CLIMATE_OPTIMA,
    DiseaseTriangleIndex,
    HostPrior,
    build_alerts,
)
from ..utils import (
    RunRecord,
    append_run_record,
    get_logger,
    git_sha,
    set_seed,
    setup_logging,
    write_json,
)

log = get_logger("adr.train.risk")

REQUIRED_WEATHER_COLS = [
    "temperature_2m_mean", "precipitation_sum", "relative_humidity_2m_mean",
    "dew_point_2m_mean", "vapour_pressure_deficit",
]


def build_index(cfg: Config, climate: pd.DataFrame, host_prior: HostPrior) -> DiseaseTriangleIndex:
    region_crops = {r.name: list(r.crops) for r in cfg.regions}
    return DiseaseTriangleIndex(cfg.disease_profile, host_prior, CROP_CLIMATE_OPTIMA)


def score_archive(cfg: Config, climate: pd.DataFrame, index: DiseaseTriangleIndex) -> pd.DataFrame:
    region_crops = {r.name: list(r.crops) for r in cfg.regions}
    log.info("Scoring archive risk index over %d rows", len(climate))
    return index.score(climate, region_crops)


def score_forecast(cfg: Config, forecast: pd.DataFrame, archive_tail: pd.DataFrame,
                   index: DiseaseTriangleIndex) -> pd.DataFrame:
    """Score the forecast with enough history for the rolling windows."""
    combined = pd.concat([archive_tail, forecast], ignore_index=True)
    combined = combined.sort_values(["region", "date"]).reset_index(drop=True)
    engineered = engineer_climate_features(combined)
    forecast_dates = set(pd.to_datetime(forecast["date"]).dt.strftime("%Y-%m-%d"))
    mask = engineered["date"].dt.strftime("%Y-%m-%d").isin(forecast_dates)
    return score_archive(cfg, engineered[mask], index)


def run(cfg: Config, skip_forecast: bool = False) -> dict[str, Any]:
    set_seed(cfg.risk.seed)
    setup_logging(logfile=cfg.paths.logs / "train_risk.log")
    started = time.time()

    provenance = Provenance(cfg.paths.artifacts / "provenance" / "downloads.json")
    features_cache = cfg.paths.data_processed / "climate_features.parquet"
    risk_cache = cfg.paths.data_processed / "risk_archive.csv.gz"

    # ------------------------------------------------------------ archive pull
    if features_cache.exists():
        log.info("Reusing cached climate features: %s", features_cache)
        climate = pd.read_parquet(features_cache)
    else:
        raw = fetch_all_regions(cfg.regions, cfg.risk.archive_start, cfg.risk.archive_end,
                                cfg.paths.data_interim / "weather_cache")
        climate = engineer_climate_features(raw)
        climate.to_parquet(features_cache, index=False)
        log.info("Climate feature store written: %s", features_cache)

    report = qc.QualityReport()
    report.checks.append(qc.check_weather_completeness(climate, REQUIRED_WEATHER_COLS))
    report.checks.append(qc.Check(
        name="climate_coverage",
        status=qc.PASS if climate["region"].nunique() == len(cfg.regions) else qc.FAIL,
        detail=f"{climate['region'].nunique()}/{len(cfg.regions)} regions present, "
               f"{climate['date'].min()} → {climate['date'].max()}",
        value={"n_regions": int(climate["region"].nunique()),
               "start": str(climate["date"].min()), "end": str(climate["date"].max())},
    ))
    report.save(cfg.paths.artifacts / "quality" / "climate_quality_report.json")

    # --------------------------------------------------------- host prior
    feature_cache = cfg.paths.data_processed / "pv_features.npz"
    if feature_cache.exists():
        y_train = np.load(feature_cache, allow_pickle=True)["y_train"]
        host_prior = HostPrior.from_labels(y_train, CLASS_NAMES, cfg.disease_profile)
    else:
        log.warning("PlantVillage features not found — using a uniform host prior")
        host_prior = HostPrior({}, {}, 0.5)

    index = build_index(cfg, climate, host_prior)

    # ------------------------------------------------------- archive scoring
    if risk_cache.exists():
        risk_archive = pd.read_csv(risk_cache)
        log.info("Reusing cached archive risk index (%d rows)", len(risk_archive))
    else:
        risk_archive = score_archive(cfg, climate, index)
        risk_archive.to_csv(risk_cache, index=False, compression="gzip")
        log.info("Archive risk index written: %s rows", len(risk_archive))

    # ---------------------------------------------------------- live forecast
    forecast_alerts = pd.DataFrame()
    forecast_risk = pd.DataFrame()
    if not skip_forecast:
        forecast_df = fetch_all_forecasts(cfg.regions, days=cfg.risk.forecast_horizon_days,
                                          cache_dir=cfg.paths.data_interim / "weather_cache")
        tail = climate.sort_values("date").groupby("region", group_keys=False).tail(90)
        forecast_risk = score_forecast(cfg, forecast_df, tail, index)
        forecast_alerts = build_alerts(forecast_risk, threshold=cfg.risk.risk_threshold)
        forecast_alerts.to_csv(cfg.paths.artifacts / "forecast_alerts.csv", index=False)
        log.info("Forecast alerts: %d rows across %d regions",
                 len(forecast_alerts), forecast_alerts["region"].nunique() if len(forecast_alerts) else 0)

    archive_alerts = build_alerts(risk_archive, threshold=cfg.risk.risk_threshold)
    archive_alerts.to_csv(cfg.paths.artifacts / "archive_alerts.csv", index=False)

    # ----------------------------------------------------------------- store
    store = Store(cfg.paths.db_path)
    store.write_climate(climate)
    store.write_risk(risk_archive, source="archive")
    if not forecast_risk.empty:
        store.write_risk(forecast_risk, source="forecast")
    if not forecast_alerts.empty:
        store.write_alerts(forecast_alerts, source="forecast")
    store.write_alerts(archive_alerts, source="archive")
    store.write_provenance(provenance.entries)
    store.close()

    # ------------------------------------------------------------ model card
    seasonality = _seasonality_summary(risk_archive)
    card = ModelCard(
        model_id=f"adr-hazard-v{cfg.version}",
        stage="hazard",
        task="Climate-driven crop disease-pressure index (0-100) and scouting-priority alerts",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        git_sha=git_sha(),
        seed=cfg.risk.seed,
        data_fingerprint={"climate_features": str(features_cache),
                          "weather_source": "Open-Meteo ERA5 archive + forecast APIs"},
        metrics={
            "n_regions": int(climate["region"].nunique()),
            "n_archive_risk_rows": int(len(risk_archive)),
            "n_archive_alerts": int(len(archive_alerts)),
            "n_forecast_alerts": int(len(forecast_alerts)),
            "risk_threshold": cfg.risk.risk_threshold,
            "host_prior": {
                "overall_diseased_share": round(host_prior.overall_diseased_share, 4),
                "per_crop": {k: round(v, 4) for k, v in host_prior.crop_diseased_share.items()},
            },
            "seasonality_peak_months": seasonality,
        },
        params={
            "archive_start": cfg.risk.archive_start,
            "archive_end": cfg.risk.archive_end,
            "forecast_horizon_days": cfg.risk.forecast_horizon_days,
            "risk_threshold": cfg.risk.risk_threshold,
            "crop_climate_optima": {k: list(v) for k, v in CROP_CLIMATE_OPTIMA.items()},
        },
        training_data=(
            "Open-Meteo daily archive (ERA5 reanalysis) and 14-day forecast for 14 agro-regions "
            "in Pakistan, India and the United States; host susceptibility measured on the real "
            "PlantVillage label distribution."
        ),
        intended_use=(
            "Prioritise field scouting: rank regions where climatic conditions currently favour "
            "a disease for a crop that is in season. Pair with the vision module to confirm what "
            "is actually growing in the field."
        ),
        limitations=[
            "The index encodes agronomic priors (documented temperature, humidity and leaf-wetness "
            "response bands) and is NOT validated against observed outbreak incidence — no "
            "field-incidence dataset is available in this build.",
            "It predicts climatic suitability for infection, not infection itself; a susceptible "
            "host and a pathogen must both be present.",
            "Region-level weather stands in for sub-field microclimate; valley and canopy effects "
            "are not resolved.",
            "Host susceptibility priors inherit PlantVillage sampling bias, which reflects an "
            "image dataset rather than field epidemiology.",
        ],
        ethical_considerations=[
            "Alerts prioritise scarce extension-worker time and must not be used to infer "
            "farmer liability or to justify input-application decisions on their own.",
            "Regions with sparse station coverage are penalised by data quality, not by disease "
            "pressure.",
        ],
    )
    save_model(cfg.paths.models / "hazard_index.joblib",
               {"index": index, "host_prior": host_prior, "crop_optima": CROP_CLIMATE_OPTIMA,
                "disease_profile": cfg.disease_profile},
               card)

    summary = {
        "n_regions": int(climate["region"].nunique()),
        "climate_rows": int(len(climate)),
        "risk_rows": int(len(risk_archive)),
        "archive_alerts": int(len(archive_alerts)),
        "forecast_alerts": int(len(forecast_alerts)),
        "host_prior": card.metrics["host_prior"],
        "seasonality": seasonality,
        "elapsed_s": round(time.time() - started, 1),
    }
    write_json(cfg.paths.artifacts / "hazard_metrics.json", summary)
    append_run_record(cfg.paths.artifacts, RunRecord(
        stage="train_hazard", started_at=started, metrics=summary,
        params=card.params, git_sha=git_sha(), seed=cfg.risk.seed,
    ))
    log.info("Hazard stage complete: %s", summary)
    return summary


def _seasonality_summary(risk_archive: pd.DataFrame, top_n: int = 12) -> list[dict[str, Any]]:
    """Peak months per region/disease — a quick sanity check on the index."""
    if risk_archive.empty:
        return []
    df = risk_archive.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    peak = (
        df.groupby(["region", "crop", "disease", "month"], observed=True)["risk_score"]
        .mean().reset_index()
    )
    idx = peak.groupby(["region", "crop", "disease"], observed=True)["risk_score"].idxmax()
    out = peak.loc[idx].sort_values("risk_score", ascending=False)
    return [
        {"region": r["region"], "crop": r["crop"], "disease": r["disease"],
         "peak_month": int(r["month"]), "peak_risk": round(float(r["risk_score"]), 2)}
        for _, r in out.head(top_n).iterrows()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the climate hazard layer")
    parser.add_argument("--config", default=None)
    parser.add_argument("--skip-forecast", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run(cfg, skip_forecast=args.skip_forecast)


if __name__ == "__main__":
    main()
