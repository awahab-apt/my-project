"""Climate-driven disease-pressure layer.

The vision module answers *what disease is this leaf showing?*. This module
answers the complementary operational question: *where and when should a
scouting team look first?*

Model
-----
For a crop-disease pair we combine four factors into a 0-100 pressure score:

  host        empirical share of diseased samples for that crop, measured on the
              real PlantVillage label distribution (not invented)
  season      phenological gate — is the crop in its growing temperature band
              right now? (thermal time, GDD base 10 °C)
  temperature pathogen response — Gaussian fit around the documented optimum band
  moisture    humidity band response × leaf-wetness accumulation response

The product is scaled by the maximum attainable score so the output is a
comparable 0-100 index across crops, diseases and regions.

Scope note (deliberate, and repeated in the model card): this is an agronomic
prior evaluated on real weather, *not* a model of observed outbreak incidence.
No field-incidence dataset is available in this build, so no such claim is
made. The layer is a prioritisation tool, not a forecast of losses.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..utils import get_logger

log = get_logger("adr.models.risk")

# Optimal cultivation temperature bands (°C) used as the phenological gate.
CROP_CLIMATE_OPTIMA: dict[str, tuple[float, float]] = {
    "Maize": (21.0, 32.0),
    "Wheat": (12.0, 24.0),
    "Rice": (24.0, 34.0),
    "Cotton": (21.0, 32.0),
    "Sugarcane": (24.0, 34.0),
    "Tomato": (18.0, 28.0),
    "Potato": (12.0, 22.0),
    "Grape": (15.0, 28.0),
    "Apple": (12.0, 24.0),
    "Peach": (16.0, 27.0),
    "Soybean": (20.0, 31.0),
    "Onion": (13.0, 25.0),
    "Vegetables": (15.0, 28.0),
    "Strawberry": (15.0, 25.0),
    "Pepper": (20.0, 30.0),
}

# Which PlantVillage crop a given profile's host crop maps onto.
_CROP_ALIASES = {"Maize": "Corn_(maize)", "Potato": "Potato", "Apple": "Apple",
                  "Tomato": "Tomato", "Grape": "Grape", "Peach": "Peach"}


def _band_response(value: pd.Series, lo: float, hi: float, softness: float = 0.35) -> pd.Series:
    """1.0 inside [lo, hi], decaying smoothly outside it."""
    span = max(hi - lo, 1e-6)
    centre = (lo + hi) / 2.0
    sigma = (span / 2.0) * (1.0 + softness)
    z = (value - centre) / sigma
    return np.exp(-0.5 * np.square(z)).clip(0.0, 1.0)


def _saturating(value: pd.Series, threshold: float, scale: float) -> pd.Series:
    """Sigmoid response to accumulated moisture, with a 50 % point at `threshold`."""
    return 1.0 / (1.0 + np.exp(-(value - threshold) / max(scale, 1e-6)))


@dataclass
class HostPrior:
    """Empirical host statistics measured on the real PlantVillage labels."""
    crop_diseased_share: dict[str, float]
    crop_disease_share: dict[tuple[str, str], float]
    overall_diseased_share: float

    @classmethod
    def from_labels(cls, labels: np.ndarray, class_names: list[str],
                    disease_profile: dict[str, Any]) -> "HostPrior":
        from ..data.classes import CROP_OF, DISEASE_OF, is_diseased

        crop_total: dict[str, int] = {}
        crop_dis: dict[str, int] = {}
        pair_total: dict[tuple[str, str], int] = {}
        for idx in labels:
            name = class_names[int(idx)]
            crop = CROP_OF[name]
            disease = DISEASE_OF[name]
            crop_total[crop] = crop_total.get(crop, 0) + 1
            pair_total[(crop, disease)] = pair_total.get((crop, disease), 0) + 1
            if is_diseased(name):
                crop_dis[crop] = crop_dis.get(crop, 0) + 1
                pair_total[(crop, "ANY")] = pair_total.get((crop, "ANY"), 0) + 1

        crop_share = {c: crop_dis.get(c, 0) / max(1, t) for c, t in crop_total.items()}
        overall = sum(crop_dis.values()) / max(1, sum(crop_total.values()))

        # Per-disease share within each crop, using the explicit PlantVillage
        # crop/disease keys carried by every profile.
        pair_share: dict[tuple[str, str], float] = {}
        for name, spec in disease_profile.items():
            pv_crop = spec.get("pv_crop")
            pv_disease = spec.get("pv_disease")
            if not pv_crop or not pv_disease:
                continue
            total = pair_total.get((pv_crop, "ANY"), 0)
            count = pair_total.get((pv_crop, pv_disease), 0)
            if total:
                pair_share[(name, pv_crop)] = count / total
        return cls(crop_share, pair_share, overall)


def profile_name(profile: dict[str, Any], disease_profile: dict[str, Any]) -> str:
    """Reverse lookup: profile name for a given profile dict."""
    for name, spec in disease_profile.items():
        if spec is profile:
            return name
    return ""


class DiseaseTriangleIndex:
    """Agronomic disease-pressure index evaluated on real weather features."""

    def __init__(self, disease_profile: dict[str, Any], host_prior: HostPrior,
                 crop_optima: dict[str, tuple[float, float]] | None = None) -> None:
        self.disease_profile = disease_profile
        self.host_prior = host_prior
        self.crop_optima = crop_optima or CROP_CLIMATE_OPTIMA
        # Fixed scale so the 0-100 index is absolute and comparable across
        # crops, diseases, regions and runs — never renormalised per frame.
        self.scale = max(
            (float(s.get("host_weight", 1.0)) for s in disease_profile.values()), default=1.0
        )

    # ------------------------------------------------------------------ core
    def score(self, climate: pd.DataFrame, region_crops: dict[str, list[str]],
              date_col: str = "date") -> pd.DataFrame:
        """Return one row per (region, date, crop, disease) with a 0-100 index."""
        rows: list[pd.DataFrame] = []
        for region, group in climate.groupby("region", sort=False):
            crops = region_crops.get(region, [])
            if not crops:
                continue
            g = group.sort_values(date_col).copy()
            for crop in crops:
                relevant = {
                    name: spec for name, spec in self.disease_profile.items()
                    if spec["crop"] == crop
                }
                if not relevant:
                    continue
                for disease, spec in relevant.items():
                    df = self._score_pair(g, crop, disease, spec, date_col)
                    rows.append(df)
        if not rows:
            return pd.DataFrame()
        out = pd.concat(rows, ignore_index=True)
        out["risk_score"] = 100.0 * out["risk_raw"].clip(lower=0.0) / max(self.scale, 1e-9)
        out["risk_score"] = out["risk_score"].clip(upper=100.0)
        return out.sort_values(["date", "region", "risk_score"], ascending=[True, True, False]).reset_index(drop=True)

    def _score_pair(self, g: pd.DataFrame, crop: str, disease: str, spec: dict[str, Any],
                    date_col: str = "date") -> pd.DataFrame:
        t_lo, t_hi = spec["temp_opt_c"]
        h_lo, h_hi = spec["humidity_opt_pct"]
        wet_threshold = float(spec.get("wetness_opt_days", 0.0))

        tmean = g.get("tmean_30d", g.get("temperature_2m_mean"))
        rh = g.get("rh_14d", g.get("relative_humidity_2m_mean"))
        wet = g.get("wetdays_14d")
        if tmean is None or rh is None or wet is None:
            raise KeyError("Climate frame must contain tmean_30d, rh_14d and wetdays_14d")

        temp_fit = _band_response(tmean.astype(float), t_lo, t_hi, softness=0.30)
        humidity_fit = _band_response(rh.astype(float), h_lo, h_hi, softness=0.45)
        if wet_threshold <= 0:
            # Pathogen does not require leaf wetness (e.g. powdery mildew).
            wetness_fit = pd.Series(np.ones(len(g)), index=g.index, dtype=float)
        else:
            wetness_fit = _saturating(wet.astype(float), wet_threshold, max(wet_threshold / 3.0, 1.0))

        crop_lo, crop_hi = self.crop_optima.get(crop, (10.0, 32.0))
        season = _band_response(tmean.astype(float), crop_lo, crop_hi, softness=0.55)

        host_crop = spec["crop"]
        # How often the crop is diseased at all — measured on the real labels.
        host_base = self.host_prior.crop_diseased_share.get(
            _CROP_ALIASES.get(host_crop, host_crop), self.host_prior.overall_diseased_share
        )
        # How important this disease is within that crop — also measured on the
        # real labels. The 0.25 floor keeps a low-prevalence disease from being
        # zeroed out while still ordering diseases by their real frequency.
        pair_share = self.host_prior.crop_disease_share.get(
            (disease, spec.get("pv_crop", host_crop))
        )
        within_crop = 0.25 + 0.75 * float(pair_share) if pair_share is not None else 1.0
        host = float(host_base) * float(spec.get("host_weight", 1.0)) * within_crop

        risk_raw = (host * season * temp_fit * humidity_fit * wetness_fit).astype(float)
        return pd.DataFrame({
            "region": g["region"].values,
            "country": g["country"].values if "country" in g.columns else region_of(g),
            "date": g[date_col].values,
            "crop": crop,
            "disease": disease,
            "disease_label": disease_label(disease, spec),
            "host_susceptibility": host,
            "season_factor": season.values,
            "temp_fit": temp_fit.values,
            "humidity_fit": humidity_fit.values,
            "wetness_fit": wetness_fit.values,
            "risk_raw": risk_raw.values,
        })

    def explain(self, row: pd.Series) -> dict[str, Any]:
        return {
            "region": row["region"],
            "date": str(row["date"]),
            "crop": row["crop"],
            "disease": row["disease"],
            "risk_score": round(float(row["risk_score"]), 2),
            "components": {
                "host_susceptibility": round(float(row["host_susceptibility"]), 4),
                "season_factor": round(float(row["season_factor"]), 4),
                "temperature_fit": round(float(row["temp_fit"]), 4),
                "humidity_fit": round(float(row["humidity_fit"]), 4),
                "leaf_wetness_fit": round(float(row["wetness_fit"]), 4),
            },
        }


def region_of(g: pd.DataFrame) -> Any:
    return g["region"].values if "region" in g.columns else None


def disease_label(profile_key: str, spec: dict[str, Any]) -> str:
    """Human-readable name for a disease profile, e.g. 'Late blight (Potato)'."""
    name = str(spec.get("pv_disease", profile_key)).rstrip("_").replace("_", " ")
    crop = spec.get("crop", "")
    return f"{name} ({crop})" if crop else name


def build_alerts(risk_df: pd.DataFrame, threshold: float = 65.0,
                 lookback_days: int = 0) -> pd.DataFrame:
    """Filter the index down to actionable alerts."""
    if risk_df.empty:
        return risk_df.copy()
    df = risk_df[risk_df["risk_score"] >= threshold].copy()
    if lookback_days:
        latest = df["date"].max()
        cutoff = pd.Timestamp(latest) - pd.Timedelta(days=lookback_days)
        df = df[df["date"] >= cutoff]
    df = df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    df["alert_level"] = pd.cut(
        df["risk_score"], bins=[-0.01, 75, 88, 100.1], labels=["WATCH", "ALERT", "CRITICAL"],
    )
    return df


def summarize_alerts(alerts: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    if alerts.empty:
        return alerts
    return alerts.head(top_n)[[
        "date", "region", "country", "crop", "disease", "risk_score", "alert_level"
    ]]
