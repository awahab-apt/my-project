"""Model-layer behaviour: evaluation axes, calibration, hazard index."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adr.data.classes import CROP_NAMES, CLASS_NAMES
from adr.models.risk import (
    CROP_CLIMATE_OPTIMA,
    DiseaseTriangleIndex,
    HostPrior,
    _band_response,
    _saturating,
    build_alerts,
)
from adr.models.vision import (
    TemperatureScaler,
    crop_probabilities,
    diseased_scores,
    evaluate_model,
    expected_calibration_error,
)


def _one_hot_probs(n: int, n_classes: int, correct: np.ndarray) -> np.ndarray:
    probs = np.full((n, n_classes), 0.01 / max(1, n_classes - 1))
    probs[np.arange(n), correct] = 0.99
    return probs


def test_evaluate_model_perfect_predictions():
    y = np.array([0, 1, 2, 3])
    probs = _one_hot_probs(4, len(CLASS_NAMES), y)
    m = evaluate_model(probs, y)
    assert m["accuracy_38class"] == 1.0
    assert m["macro_f1_38class"] == 1.0
    assert m["accuracy_14crop"] == 1.0
    assert m["expected_calibration_error"] == pytest.approx(0.01, abs=0.02)


def test_evaluate_model_random_is_near_chance():
    rng = np.random.default_rng(3)
    y = rng.integers(0, len(CLASS_NAMES), 200)
    probs = rng.dirichlet(np.ones(len(CLASS_NAMES)), size=200)
    m = evaluate_model(probs, y)
    assert m["accuracy_38class"] < 0.15


def test_crop_probabilities_sum_to_one():
    rng = np.random.default_rng(5)
    probs = rng.dirichlet(np.ones(len(CLASS_NAMES)), size=20)
    cp = crop_probabilities(probs)
    assert cp.shape == (20, len(CROP_NAMES))
    assert np.allclose(cp.sum(axis=1), 1.0, atol=1e-8)


def test_diseased_scores_zero_for_healthy_only():
    healthy = [i for i, c in enumerate(CLASS_NAMES) if c.endswith("___healthy")]
    probs = np.zeros((1, len(CLASS_NAMES)))
    probs[0, healthy[0]] = 1.0
    assert diseased_scores(probs)[0] == pytest.approx(0.0)


def test_expected_calibration_error_is_low_for_confident_correct_model():
    y = np.array([0, 1, 2, 3, 4])
    probs = _one_hot_probs(5, len(CLASS_NAMES), y)
    assert expected_calibration_error(probs, y) < 0.05


def test_temperature_scaling_reduces_nll_on_overconfident_model():
    rng = np.random.default_rng(11)
    n, k = 4000, len(CLASS_NAMES)
    y = rng.integers(0, k, n)
    probs = rng.dirichlet(np.ones(k) * 0.35, size=n)
    # Push probabilities to extremes to simulate over-confidence.
    probs = probs ** 3 / (probs ** 3).sum(axis=1, keepdims=True)
    probs = np.clip(probs, 1e-9, 1)
    probs /= probs.sum(axis=1, keepdims=True)

    def nll(p):
        return float(-np.mean(np.log(np.clip(p[np.arange(n), y], 1e-12, 1))))

    scaler = TemperatureScaler().fit(probs, y)
    assert scaler.temperature_ > 1.0
    assert nll(scaler.transform(probs)) <= nll(probs) + 1e-9


def test_temperature_scaler_preserves_argmax():
    rng = np.random.default_rng(13)
    probs = rng.dirichlet(np.ones(len(CLASS_NAMES)), size=50)
    scaler = TemperatureScaler().fit(probs, rng.integers(0, len(CLASS_NAMES), 50))
    out = scaler.transform(probs)
    assert np.array_equal(probs.argmax(axis=1), out.argmax(axis=1))


def test_band_response_peaks_inside_band():
    s = pd.Series([15.0, 25.0, 35.0])
    resp = _band_response(s, 20.0, 30.0)
    assert resp.iloc[1] > resp.iloc[0]
    assert resp.iloc[1] > resp.iloc[2]


def test_saturating_response_is_monotonic():
    s = pd.Series([0.0, 10.0, 40.0, 100.0])
    resp = _saturating(s, threshold=20.0, scale=5.0)
    assert resp.is_monotonic_increasing
    assert resp.iloc[0] < resp.iloc[-1]


def _fake_climate(region: str, tmean: float, rh: float, wetdays: float, n: int = 3) -> pd.DataFrame:
    return pd.DataFrame({
        "region": [region] * n,
        "country": ["Testland"] * n,
        "date": pd.date_range("2024-06-01", periods=n),
        "tmean_30d": [tmean] * n,
        "rh_14d": [rh] * n,
        "wetdays_14d": [wetdays] * n,
    })


def test_hazard_index_is_higher_under_favourable_conditions():
    prior = HostPrior(crop_diseased_share={"Potato": 0.5}, crop_disease_share={}, overall_diseased_share=0.5)
    profile = {"Late_blight": {"temp_opt_c": (10.0, 20.0), "humidity_opt_pct": (85.0, 100.0),
                               "wetness_opt_days": 6.0, "host_weight": 1.25, "crop": "Potato"}}
    index = DiseaseTriangleIndex(profile, prior, CROP_CLIMATE_OPTIMA)
    good = index.score(_fake_climate("R1", 15.0, 92.0, 12.0), {"R1": ["Potato"]})
    bad = index.score(_fake_climate("R1", 32.0, 40.0, 0.0), {"R1": ["Potato"]})
    assert good["risk_score"].iloc[0] > bad["risk_score"].iloc[0]
    assert good["risk_score"].iloc[0] > 0


def test_hazard_index_only_scores_crops_with_profiles():
    prior = HostPrior({}, {}, 0.5)
    profile = {"Late_blight": {"temp_opt_c": (10.0, 20.0), "humidity_opt_pct": (85.0, 100.0),
                               "wetness_opt_days": 6.0, "host_weight": 1.0, "crop": "Potato"}}
    index = DiseaseTriangleIndex(profile, prior, CROP_CLIMATE_OPTIMA)
    out = index.score(_fake_climate("R1", 15.0, 90.0, 10.0), {"R1": ["Potato", "Wheat"]})
    assert set(out["crop"]) == {"Potato"}


def test_build_alerts_filters_below_threshold():
    df = pd.DataFrame({
        "region": ["R1", "R1"], "country": ["X", "X"],
        "date": pd.to_datetime(["2024-06-01", "2024-06-02"]),
        "crop": ["Potato", "Potato"], "disease": ["Late_blight", "Late_blight"],
        "risk_score": [80.0, 30.0], "risk_raw": [0.8, 0.3],
    })
    alerts = build_alerts(df, threshold=65.0)
    assert len(alerts) == 1
    assert alerts["risk_score"].iloc[0] == 80.0
    assert alerts["alert_level"].iloc[0] in {"WATCH", "ALERT", "CRITICAL"}


def test_host_prior_measured_from_labels():
    labels = np.array([0, 1, 2, 3])  # 3 diseased apple classes + 1 healthy
    prior = HostPrior.from_labels(labels, CLASS_NAMES, {})
    assert prior.crop_diseased_share["Apple"] == pytest.approx(0.75)
    assert prior.overall_diseased_share == pytest.approx(0.75)
