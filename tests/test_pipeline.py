"""End-to-end pipeline tests over the real artefacts (skipped if absent)."""
from __future__ import annotations

import json

import numpy as np
import pytest


def test_feature_cache_shape_matches_dataset(trained_artifacts):
    cache = trained_artifacts.paths.data_processed / "pv_features.npz"
    if not cache.exists():
        pytest.skip("feature cache absent")
    data = np.load(cache, allow_pickle=True)
    assert data["X_train"].shape[0] == 54_381 - 10_878
    assert data["X_test"].shape[0] == 10_878
    assert data["X_train"].shape[1] == data["X_test"].shape[1]
    assert np.isfinite(data["X_train"]).all()


def test_vision_metrics_are_self_consistent(trained_artifacts):
    path = trained_artifacts.paths.artifacts / "vision_metrics.json"
    if not path.exists():
        pytest.skip("vision metrics absent")
    metrics = json.loads(path.read_text())
    assert 0.0 < metrics["test"]["accuracy_38class"] <= 1.0
    assert 0.0 < metrics["test"]["macro_f1_38class"] <= 1.0
    assert metrics["test"]["accuracy_14crop"] >= metrics["test"]["accuracy_38class"] - 0.15
    # The leakage-audited score can only be at or below the raw score.
    assert metrics["leakage_audited"]["accuracy_38class"] <= metrics["test"]["accuracy_38class"] + 1e-9


def test_model_beats_trivial_baselines(trained_artifacts):
    path = trained_artifacts.paths.artifacts / "vision_metrics.json"
    if not path.exists():
        pytest.skip("vision metrics absent")
    metrics = json.loads(path.read_text())
    base = metrics["baselines"]
    assert metrics["test"]["accuracy_38class"] > base["majority_class_baseline_accuracy"]
    assert metrics["test"]["macro_f1_38class"] > base["uniform_probability_macro_f1"]


def test_quality_report_has_no_failures(trained_artifacts):
    path = trained_artifacts.paths.artifacts / "quality" / "dataset_quality_report.json"
    if not path.exists():
        pytest.skip("quality report absent")
    report = json.loads(path.read_text())
    assert report["overall"] == "PASS", [c for c in report["checks"] if c["status"] == "FAIL"]


def test_hazard_metrics_cover_all_regions(trained_artifacts):
    path = trained_artifacts.paths.artifacts / "hazard_metrics.json"
    if not path.exists():
        pytest.skip("hazard metrics absent")
    metrics = json.loads(path.read_text())
    assert metrics["n_regions"] == len(trained_artifacts.regions)
    assert metrics["risk_rows"] > 0


def test_model_card_records_limitations(trained_artifacts):
    card = trained_artifacts.paths.models / "vision_model.card.json"
    if not card.exists():
        pytest.skip("model card absent")
    payload = json.loads(card.read_text())
    assert payload["limitations"], "a model card without limitations is not acceptable"
    assert payload["data_fingerprint"]
    assert payload["seed"]
