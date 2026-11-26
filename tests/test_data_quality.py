"""Data-quality gate behaviour."""
from __future__ import annotations

import numpy as np
import pytest

from adr.data import quality as qc


def test_class_distribution_gate_fails_on_missing_classes():
    labels = np.array([0] * 100 + [1] * 5)
    check = qc.check_class_distribution(labels, min_per_class=20)
    assert check.status == qc.FAIL
    assert "min=5" in check.detail


def test_class_distribution_gate_passes_on_balanced_data():
    labels = np.repeat(np.arange(4), 25)
    check = qc.check_class_distribution(labels, min_per_class=20, max_ratio=2.0)
    assert check.status == qc.PASS


def test_duplicate_detection_finds_exact_duplicates():
    hashes = np.array([0b1010, 0b1010, 0b1111], dtype=np.uint64)
    mask = qc.within_split_duplicates(hashes, threshold=0)
    assert mask.tolist() == [True, True, False]


def test_leakage_mask_identifies_test_rows_matching_train():
    train = np.array([0, 1, 2, 3], dtype=np.uint64)
    test = np.array([0, 9, 3, 7], dtype=np.uint64)
    mask = qc.nearest_duplicate_mask(train, test, threshold=0)
    assert mask.tolist() == [True, False, True, False]


def test_leakage_mask_respects_hamming_threshold():
    train = np.array([0b0000], dtype=np.uint64)
    test = np.array([0b0011], dtype=np.uint64)
    assert not qc.nearest_duplicate_mask(train, test, threshold=1).any()
    assert qc.nearest_duplicate_mask(train, test, threshold=2).any()


def test_weather_completeness_gate_flags_missing_column():
    import pandas as pd

    df = pd.DataFrame({"temperature_2m_mean": [1.0, 2.0], "precipitation_sum": [0.0, None]})
    check = qc.check_weather_completeness(df, ["temperature_2m_mean", "precipitation_sum"])
    assert check.status in (qc.WARN, qc.FAIL)
    assert "precipitation_sum" in check.value


def test_quality_report_raises_on_failure():
    report = qc.QualityReport()
    report.add("ok", True, "fine")
    assert report.passed
    report.add("bad", False, "broken")
    assert not report.passed
    with pytest.raises(RuntimeError, match="bad"):
        report.raise_if_failed()


def test_quality_report_serialises():
    report = qc.QualityReport()
    report.add("ok", True, "fine", value=1)
    payload = report.to_dict()
    assert payload["overall"] == qc.PASS
    assert payload["n_checks"] == 1
    assert payload["checks"][0]["name"] == "ok"
