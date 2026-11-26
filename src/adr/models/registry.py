"""Model registry: persistence, model cards and provenance-bound artefacts.

Nothing is saved without a card: metrics, the exact training data fingerprint,
the git SHA, the seed and — importantly — the known limitations.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ..utils import get_logger, sha256_file, write_json

log = get_logger("adr.models.registry")


@dataclass
class ModelCard:
    model_id: str
    stage: str
    task: str
    created_at: str
    git_sha: str
    seed: int
    data_fingerprint: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    label_space: list[str] = field(default_factory=list)
    training_data: str = ""
    intended_use: str = ""
    limitations: list[str] = field(default_factory=list)
    ethical_considerations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "stage": self.stage,
            "task": self.task,
            "created_at": self.created_at,
            "git_sha": self.git_sha,
            "seed": self.seed,
            "data_fingerprint": self.data_fingerprint,
            "metrics": self.metrics,
            "params": self.params,
            "feature_names": self.feature_names,
            "label_space": self.label_space,
            "training_data": self.training_data,
            "intended_use": self.intended_use,
            "limitations": self.limitations,
            "ethical_considerations": self.ethical_considerations,
        }


def save_model(
    path: str | Path,
    model: Any,
    card: ModelCard,
    extra: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "extra": extra or {}}, out, compress=3)
    write_json(out.with_suffix(".card.json"), card.to_dict())
    log.info("Saved model %s (%.1f MB) + model card", out.name, out.stat().st_size / 1e6)
    return out


def load_model(path: str | Path) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    p = Path(path)
    blob = joblib.load(p)
    card_path = p.with_suffix(".card.json")
    card = json.loads(card_path.read_text()) if card_path.exists() else {}
    return blob["model"], card, blob.get("extra", {})


def fingerprint(paths: dict[str, Path]) -> dict[str, Any]:
    """SHA-256 of each artefact that the model was trained on."""
    out: dict[str, Any] = {}
    for name, p in paths.items():
        p = Path(p)
        if p.exists():
            out[name] = {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
    return out


def summarise_metrics(metrics: dict[str, Any], keys: list[str]) -> dict[str, float]:
    return {k: float(metrics[k]) for k in keys if k in metrics and isinstance(metrics[k], (int, float))}


def safe_float(x: Any) -> float:
    try:
        v = float(x)
    except Exception:
        return float("nan")
    return v if np.isfinite(v) else float("nan")
