"""Central configuration for the Agri Outbreak Radar platform.

Every tunable that affects a reported number lives here so that a run is
reproducible from a single file plus a git SHA.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"


@dataclass
class Paths:
    root: Path
    data_raw: Path
    data_interim: Path
    data_processed: Path
    artifacts: Path
    reports: Path
    figures: Path
    models: Path
    logs: Path

    @property
    def db_path(self) -> Path:
        return self.data_processed / "radar.sqlite"


@dataclass
class VisionConfig:
    image_size: int = 128
    seed: int = 20260219
    # Feature extraction
    h_bins: int = 32
    s_bins: int = 16
    v_bins: int = 32
    rgb_bins: int = 32
    spatial_grid: int = 4
    texture_bins: int = 32
    lbp_bins: int = 10
    # Leakage audit
    phash_duplicate_threshold: int = 6
    # Validation
    val_fraction: float = 0.15
    # LightGBM (tuned for a 2-core CPU budget: 38 classes x 250 trees)
    lgbm_estimators: int = 250
    lgbm_learning_rate: float = 0.12
    lgbm_num_leaves: int = 31
    lgbm_min_child_samples: int = 30
    lgbm_subsample: float = 0.9
    lgbm_subsample_freq: int = 1
    lgbm_colsample_bytree: float = 0.7
    lgbm_reg_lambda: float = 1.0
    lgbm_max_bin: int = 127
    n_jobs: int = max(1, (os.cpu_count() or 2))
    # Calibration
    calibration_method: str = "temperature"  # temperature | isotonic
    shap_background: int = 256
    shap_explain_samples: int = 40


@dataclass
class RiskConfig:
    """Climate-driven disease-pressure layer configuration."""
    seed: int = 20260219
    archive_start: str = "2015-01-01"
    archive_end: str = "2025-12-31"
    risk_threshold: float = 65.0
    forecast_horizon_days: int = 14
    min_host_susceptibility: float = 0.05


@dataclass
class AgroRegion:
    name: str
    country: str
    latitude: float
    longitude: float
    crops: list[str]
    timezone: str = "auto"


# Real agro-regions spanning the climatic zones their CV's projects operate in.
AGRO_REGIONS: list[AgroRegion] = [
    AgroRegion("Lahore", "Pakistan", 31.5204, 74.3588, ["Wheat", "Rice", "Cotton", "Tomato", "Potato"]),
    AgroRegion("Faisalabad", "Pakistan", 31.4504, 73.1350, ["Wheat", "Rice", "Sugarcane", "Cotton", "Tomato", "Potato"]),
    AgroRegion("Multan", "Pakistan", 30.1575, 71.5249, ["Wheat", "Rice", "Cotton", "Tomato"]),
    AgroRegion("Peshawar", "Pakistan", 34.0151, 71.5249, ["Wheat", "Maize", "Potato", "Tomato", "Peach", "Vegetables"]),
    AgroRegion("Sukkur", "Pakistan", 27.7052, 68.8574, ["Cotton", "Wheat", "Rice", "Tomato"]),
    AgroRegion("Quetta", "Pakistan", 30.1798, 66.9750, ["Wheat", "Potato", "Tomato"]),
    AgroRegion("Hyderabad_PK", "Pakistan", 25.3960, 68.3578, ["Cotton", "Rice", "Tomato", "Vegetables"]),
    AgroRegion("Ludhiana", "India", 30.9010, 75.8573, ["Wheat", "Rice", "Cotton", "Tomato", "Maize"]),
    AgroRegion("Nashik", "India", 19.9975, 73.7898, ["Grape", "Tomato", "Onion", "Peach"]),
    AgroRegion("Hyderabad_IN", "India", 17.3850, 78.4867, ["Rice", "Cotton", "Tomato", "Maize"]),
    AgroRegion("Des Moines", "USA", 41.5868, -93.6250, ["Maize", "Soybean"]),
    AgroRegion("Fresno", "USA", 36.7378, -119.7871, ["Grape", "Tomato", "Apple"]),
    AgroRegion("Salinas", "USA", 36.6777, -121.6555, ["Strawberry", "Tomato", "Apple", "Peach", "Vegetables"]),
    AgroRegion("Gainesville_FL", "USA", 29.6516, -82.3248, ["Tomato", "Vegetables"]),
]

# Agronomic suitability windows (documented disease-triangle priors).
# temp_opt_c: optimal temperature band for the pathogen; humidity_opt_pct: band of
# relative humidity that favours infection; wetness_opt_days: number of humid,
# pathogen-active days over a 14-day window that enables sporulation. A value of
# 0 means the pathogen does not require leaf wetness (e.g. powdery mildew).
DISEASE_PROFILE: dict[str, dict[str, Any]] = {
    "Potato_Late_blight": {
        "temp_opt_c": (10.0, 20.0),
        "humidity_opt_pct": (85.0, 100.0),
        "wetness_opt_days": 6.0,
        "host_weight": 1.25,
        "crop": "Potato",
        "pv_crop": "Potato",
        "pv_disease": "Late_blight",
    },
    "Potato_Early_blight": {
        "temp_opt_c": (20.0, 30.0),
        "humidity_opt_pct": (75.0, 95.0),
        "wetness_opt_days": 3.0,
        "host_weight": 1.05,
        "crop": "Potato",
        "pv_crop": "Potato",
        "pv_disease": "Early_blight",
    },
    "Apple_Apple_scab": {
        "temp_opt_c": (12.0, 22.0),
        "humidity_opt_pct": (80.0, 100.0),
        "wetness_opt_days": 5.0,
        "host_weight": 1.1,
        "crop": "Apple",
        "pv_crop": "Apple",
        "pv_disease": "Apple_scab",
    },
    "Apple_Black_rot": {
        "temp_opt_c": (20.0, 28.0),
        "humidity_opt_pct": (75.0, 95.0),
        "wetness_opt_days": 3.0,
        "host_weight": 1.0,
        "crop": "Apple",
        "pv_crop": "Apple",
        "pv_disease": "Black_rot",
    },
    "Apple_Cedar_apple_rust": {
        "temp_opt_c": (15.0, 25.0),
        "humidity_opt_pct": (75.0, 95.0),
        "wetness_opt_days": 2.0,
        "host_weight": 0.95,
        "crop": "Apple",
        "pv_crop": "Apple",
        "pv_disease": "Cedar_apple_rust",
    },
    "Maize_Common_rust": {
        "temp_opt_c": (15.0, 25.0),
        "humidity_opt_pct": (75.0, 95.0),
        "wetness_opt_days": 3.0,
        "host_weight": 1.0,
        "crop": "Maize",
        "pv_crop": "Corn_(maize)",
        "pv_disease": "Common_rust_",
    },
    "Maize_Northern_Leaf_Blight": {
        "temp_opt_c": (20.0, 28.0),
        "humidity_opt_pct": (80.0, 98.0),
        "wetness_opt_days": 4.0,
        "host_weight": 1.15,
        "crop": "Maize",
        "pv_crop": "Corn_(maize)",
        "pv_disease": "Northern_Leaf_Blight",
    },
    "Maize_Cercospora_leaf_spot": {
        "temp_opt_c": (25.0, 32.0),
        "humidity_opt_pct": (80.0, 98.0),
        "wetness_opt_days": 4.0,
        "host_weight": 1.05,
        "crop": "Maize",
        "pv_crop": "Corn_(maize)",
        "pv_disease": "Cercospora_leaf_spot Gray_leaf_spot",
    },
    "Grape_Black_rot": {
        "temp_opt_c": (20.0, 28.0),
        "humidity_opt_pct": (75.0, 95.0),
        "wetness_opt_days": 3.0,
        "host_weight": 1.0,
        "crop": "Grape",
        "pv_crop": "Grape",
        "pv_disease": "Black_rot",
    },
    "Grape_Esca": {
        "temp_opt_c": (20.0, 32.0),
        "humidity_opt_pct": (60.0, 90.0),
        "wetness_opt_days": 1.0,
        "host_weight": 0.9,
        "crop": "Grape",
        "pv_crop": "Grape",
        "pv_disease": "Esca_(Black_Measles)",
    },
    "Grape_Leaf_blight": {
        "temp_opt_c": (24.0, 30.0),
        "humidity_opt_pct": (80.0, 98.0),
        "wetness_opt_days": 5.0,
        "host_weight": 1.05,
        "crop": "Grape",
        "pv_crop": "Grape",
        "pv_disease": "Leaf_blight_(Isariopsis_Leaf_Spot)",
    },
    "Tomato_Leaf_Mold": {
        "temp_opt_c": (20.0, 28.0),
        "humidity_opt_pct": (85.0, 100.0),
        "wetness_opt_days": 5.0,
        "host_weight": 1.1,
        "crop": "Tomato",
        "pv_crop": "Tomato",
        "pv_disease": "Leaf_Mold",
    },
    "Tomato_Septoria_leaf_spot": {
        "temp_opt_c": (15.0, 25.0),
        "humidity_opt_pct": (80.0, 95.0),
        "wetness_opt_days": 3.0,
        "host_weight": 1.0,
        "crop": "Tomato",
        "pv_crop": "Tomato",
        "pv_disease": "Septoria_leaf_spot",
    },
    "Tomato_Target_Spot": {
        "temp_opt_c": (22.0, 30.0),
        "humidity_opt_pct": (75.0, 95.0),
        "wetness_opt_days": 2.0,
        "host_weight": 0.95,
        "crop": "Tomato",
        "pv_crop": "Tomato",
        "pv_disease": "Target_Spot",
    },
    "Tomato_Bacterial_spot": {
        "temp_opt_c": (22.0, 32.0),
        "humidity_opt_pct": (70.0, 92.0),
        "wetness_opt_days": 2.0,
        "host_weight": 0.9,
        "crop": "Tomato",
        "pv_crop": "Tomato",
        "pv_disease": "Bacterial_spot",
    },
    "Tomato_Late_blight": {
        "temp_opt_c": (10.0, 20.0),
        "humidity_opt_pct": (85.0, 100.0),
        "wetness_opt_days": 6.0,
        "host_weight": 1.2,
        "crop": "Tomato",
        "pv_crop": "Tomato",
        "pv_disease": "Late_blight",
    },
    "Peach_Bacterial_spot": {
        "temp_opt_c": (20.0, 30.0),
        "humidity_opt_pct": (75.0, 95.0),
        "wetness_opt_days": 3.0,
        "host_weight": 0.9,
        "crop": "Peach",
        "pv_crop": "Peach",
        "pv_disease": "Bacterial_spot",
    },
}


@dataclass
class Config:
    paths: Paths
    vision: VisionConfig
    risk: RiskConfig
    regions: list[AgroRegion] = field(default_factory=lambda: list(AGRO_REGIONS))
    disease_profile: dict[str, Any] = field(default_factory=lambda: dict(DISEASE_PROFILE))
    project_name: str = "Agri Outbreak Radar"
    version: str = "1.0.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "version": self.version,
            "vision": asdict(self.vision),
            "risk": asdict(self.risk),
            "regions": [asdict(r) for r in self.regions],
        }


def _apply_overrides(cfg: Config, overrides: dict[str, Any]) -> Config:
    for key, value in (overrides or {}).items():
        section, _, field_name = key.partition(".")
        target = getattr(cfg, section, None)
        if target is None or not hasattr(target, field_name):
            continue
        setattr(target, field_name, value)
    return cfg


def load_config(path: str | os.PathLike | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load configuration from YAML, applying optional dot-path overrides."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text()) or {}

    paths = Paths(
        root=REPO_ROOT,
        data_raw=REPO_ROOT / "data" / "raw",
        data_interim=REPO_ROOT / "data" / "interim",
        data_processed=REPO_ROOT / "data" / "processed",
        artifacts=REPO_ROOT / "artifacts",
        reports=REPO_ROOT / "artifacts" / "reports",
        figures=REPO_ROOT / "artifacts" / "figures",
        models=REPO_ROOT / "artifacts" / "models",
        logs=REPO_ROOT / "artifacts" / "logs",
    )
    for p in (paths.data_raw, paths.data_interim, paths.data_processed, paths.artifacts,
              paths.reports, paths.figures, paths.models, paths.logs):
        p.mkdir(parents=True, exist_ok=True)

    vision = VisionConfig()
    for k, v in (raw.get("vision") or {}).items():
        if hasattr(vision, k):
            setattr(vision, k, v)
    risk = RiskConfig()
    for k, v in (raw.get("risk") or {}).items():
        if hasattr(risk, k):
            setattr(risk, k, v)

    cfg = Config(
        paths=paths,
        vision=vision,
        risk=risk,
        regions=[AgroRegion(**r) for r in raw["regions"]] if raw.get("regions") else list(AGRO_REGIONS),
        disease_profile=raw.get("disease_profile") or dict(DISEASE_PROFILE),
        project_name=raw.get("project_name", "Agri Outbreak Radar"),
        version=raw.get("version", "1.0.0"),
    )
    return _apply_overrides(cfg, overrides or {})
