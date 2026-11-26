"""FastAPI service exposing the triage model and the hazard layer.

Run with:  uvicorn adr.serve.api:app --reload
"""
from __future__ import annotations

import io
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ..config import load_config
from ..data.classes import CROP_OF, DISEASE_OF, PRETTY_NAMES, is_diseased
from ..data.store import Store
from ..features.image_features import ImageFeatureExtractor
from ..models.registry import load_model
from ..models.vision import align_to_label_space
from ..utils import get_logger

log = get_logger("adr.serve")

SERVICE_VERSION = "1.0.0"


class PredictionResponse(BaseModel):
    prediction_id: int | None = None
    model_id: str
    top_class: str
    top_class_readable: str
    top_crop: str
    top_disease: str
    confidence: float
    diseased_probability: float
    calibrated: bool
    latency_ms: float
    top3: list[dict[str, Any]] = Field(default_factory=list)
    explanation: dict[str, Any] = Field(default_factory=dict)


class Alert(BaseModel):
    region: str
    country: str | None = None
    date: str
    crop: str
    disease: str
    risk_score: float
    alert_level: str | None = None
    source: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    database_present: bool
    n_regions: int | None = None
    latest_alert_date: str | None = None


@lru_cache(maxsize=1)
def _settings():
    return load_config()


@lru_cache(maxsize=1)
def _bundle():
    cfg = _settings()
    path = Path(cfg.paths.models) / "vision_model.joblib"
    if not path.exists():
        return None
    model, card, _ = load_model(path)
    extractor = ImageFeatureExtractor(**model["feature_params"])
    return {"model": model["model"], "scaler": model["scaler"],
            "class_names": model["class_names"], "card": card,
            "extractor": extractor, "model_id": card.get("model_id", "unknown")}


@lru_cache(maxsize=1)
def _store():
    cfg = _settings()
    if not cfg.paths.db_path.exists():
        return None
    return Store(cfg.paths.db_path)


app = FastAPI(
    title="Agri Outbreak Radar API",
    version=SERVICE_VERSION,
    description=(
        "Crop disease triage (PlantVillage-trained) and climate-driven scouting-priority "
        "alerts (Open-Meteo)."
    ),
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


def _predict_bytes(raw: bytes, store: Store | None) -> PredictionResponse:
    bundle = _bundle()
    if bundle is None:
        raise HTTPException(status_code=503, detail="Vision model is not trained yet")
    t0 = time.perf_counter()
    try:
        feats = bundle["extractor"].transform_one(raw)[None, :]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    raw_probs = align_to_label_space(bundle["model"].predict_proba(feats), bundle["model"],
                                     len(bundle["class_names"]))
    probs = bundle["scaler"].transform(raw_probs)
    latency = (time.perf_counter() - t0) * 1000

    class_names = bundle["class_names"]
    order = np.argsort(probs[0])[::-1]
    top3 = [
        {
            "class": class_names[i],
            "readable": PRETTY_NAMES.get(class_names[i], class_names[i]),
            "crop": CROP_OF[class_names[i]],
            "disease": DISEASE_OF[class_names[i]],
            "probability": float(probs[0][i]),
        }
        for i in order[:3]
    ]
    top_cls = class_names[order[0]]
    diseased_mask = np.array([is_diseased(c) for c in class_names])
    diseased_prob = float(probs[0][diseased_mask].sum())

    explanation: dict[str, Any] = {}
    try:
        import shap

        model_obj = bundle["model"]
        if hasattr(model_obj, "named_steps") and "clf" in model_obj.named_steps:
            # Exact linear attribution for a scaled linear model.
            scaler = model_obj.named_steps["scale"]
            clf = model_obj.named_steps["clf"]
            coefs = clf.coef_ if clf.coef_.ndim == 2 else clf.coef_[None, :]
            contrib = ((feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-9)) @ coefs.T
            contrib = np.abs(contrib).mean(axis=1)[0]
            method = "exact linear attribution (coef x centred/scaled feature)"
        else:
            explainer = shap.TreeExplainer(model_obj)
            sv = explainer.shap_values(feats)
            if isinstance(sv, list):
                contrib = np.stack([np.abs(v[0]) for v in sv], axis=-1).mean(axis=1)[0]
            elif np.ndim(sv) == 3:
                contrib = np.abs(sv[0]).mean(axis=1)
            else:
                contrib = np.abs(np.asarray(sv)[0])
            method = "TreeSHAP mean |contribution|"
        names = bundle["extractor"].feature_names_
        top_idx = np.argsort(-contrib)[:8]
        explanation = {
            "method": method,
            "top_contributing_features": [
                {"feature": names[i], "mean_abs_contribution": float(contrib[i])} for i in top_idx
            ],
        }
    except Exception as exc:  # noqa: BLE001
        explanation = {"method": "unavailable", "detail": str(exc)}

    prediction_id = None
    if store is not None:
        try:
            prediction_id = store.write_prediction({
                "model_id": bundle["model_id"],
                "top_class": top_cls,
                "top_crop": CROP_OF[top_cls],
                "top_confidence": float(probs[0][order[0]]),
                "diseased_probability": diseased_prob,
                "top3": top3,
                "latency_ms": latency,
            })
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not persist prediction: %s", exc)

    return PredictionResponse(
        prediction_id=prediction_id,
        model_id=bundle["model_id"],
        top_class=top_cls,
        top_class_readable=PRETTY_NAMES.get(top_cls, top_cls),
        top_crop=CROP_OF[top_cls],
        top_disease=DISEASE_OF[top_cls],
        confidence=float(probs[0][order[0]]),
        diseased_probability=diseased_prob,
        calibrated=True,
        latency_ms=round(latency, 2),
        top3=top3,
        explanation=explanation,
    )


@app.get("/", tags=["meta"])
def root() -> dict[str, Any]:
    return {
        "service": "Agri Outbreak Radar API",
        "version": SERVICE_VERSION,
        "docs": "/docs",
        "endpoints": [
            "GET /health", "GET /model/card", "POST /predict", "POST /predict/batch",
            "GET /alerts", "GET /risk/series", "GET /regions", "GET /metrics/predictions",
        ],
    }


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    cfg = _settings()
    store = _store()
    n_regions, latest = None, None
    if store is not None:
        try:
            n_regions = int(store.query("SELECT COUNT(DISTINCT region) AS n FROM risk_scores").iloc[0]["n"])
            row = store.query("SELECT MAX(date) AS d FROM alerts").iloc[0]
            latest = row["d"] if row is not None else None
        except Exception:
            pass
    return HealthResponse(
        status="ok",
        version=SERVICE_VERSION,
        model_loaded=_bundle() is not None,
        database_present=store is not None,
        n_regions=n_regions,
        latest_alert_date=latest,
    )


@app.get("/model/card", tags=["meta"])
def model_card() -> dict[str, Any]:
    bundle = _bundle()
    if bundle is None:
        raise HTTPException(status_code=503, detail="Vision model is not trained yet")
    return bundle["card"]


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload")
    return _predict_bytes(raw, _store())


@app.post("/predict/batch", tags=["inference"])
async def predict_batch(files: list[UploadFile] = File(...)) -> list[PredictionResponse]:
    if len(files) > 64:
        raise HTTPException(status_code=413, detail="At most 64 images per batch")
    store = _store()
    out: list[PredictionResponse] = []
    for f in files:
        raw = await f.read()
        if raw:
            out.append(_predict_bytes(raw, store))
    return out


@app.get("/alerts", response_model=list[Alert], tags=["hazard"])
def alerts(
    region: str | None = Query(default=None),
    crop: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    source: str | None = Query(default=None, pattern="^(archive|forecast)$"),
) -> list[Alert]:
    store = _store()
    if store is None:
        raise HTTPException(status_code=503, detail="Hazard database not available")
    df = store.alerts(region=region, crop=crop, limit=limit, source=source)
    return [Alert(**row) for row in df.to_dict("records")]


@app.get("/risk/series", tags=["hazard"])
def risk_series(
    region: str = Query(...),
    crop: str = Query(...),
    disease: str | None = Query(default=None),
    source: str | None = Query(default=None, pattern="^(archive|forecast)$"),
) -> list[dict[str, Any]]:
    store = _store()
    if store is None:
        raise HTTPException(status_code=503, detail="Hazard database not available")
    df = store.risk_series(region=region, crop=crop, disease=disease, source=source)
    return df.to_dict("records")


@app.get("/regions", tags=["hazard"])
def regions() -> list[dict[str, Any]]:
    cfg = _settings()
    return [
        {"name": r.name, "country": r.country, "latitude": r.latitude,
         "longitude": r.longitude, "crops": r.crops}
        for r in cfg.regions
    ]


@app.get("/metrics/predictions", tags=["meta"])
def prediction_metrics() -> dict[str, Any]:
    store = _store()
    if store is None:
        raise HTTPException(status_code=503, detail="Hazard database not available")
    stats = store.prediction_stats()
    recent = store.query(
        "SELECT created_at, top_class, top_crop, top_confidence, diseased_probability, latency_ms "
        "FROM predictions ORDER BY prediction_id DESC LIMIT 20"
    )
    return {"summary": stats, "recent": recent.to_dict("records")}
