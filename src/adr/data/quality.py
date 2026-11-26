"""Data-quality gates.

Quality checks run *before* training and their verdicts are recorded as an
artefact. A gate failure is a hard stop, not a warning — the point is that a
published number can never rest on a silently broken dataset.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import get_logger, write_json

log = get_logger("adr.data.quality")

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"


@dataclass
class Check:
    name: str
    status: str
    detail: str
    value: Any = None
    threshold: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "value": self.value,
            "threshold": self.threshold,
        }


@dataclass
class QualityReport:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str, value: Any = None,
            threshold: Any = None, warn_only: bool = False) -> None:
        status = PASS if ok else (WARN if warn_only else FAIL)
        self.checks.append(Check(name, status, detail, value, threshold))
        log.info("[%s] %s — %s", status, name, detail)

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.status == FAIL]

    @property
    def passed(self) -> bool:
        return not self.failed

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": PASS if self.passed else FAIL,
            "n_checks": len(self.checks),
            "n_failed": len(self.failed),
            "n_warned": len([c for c in self.checks if c.status == WARN]),
            "checks": [c.to_dict() for c in self.checks],
        }

    def save(self, path: str | Path) -> Path:
        return write_json(path, self.to_dict())

    def raise_if_failed(self) -> None:
        if self.failed:
            names = ", ".join(c.name for c in self.failed)
            raise RuntimeError(f"Data quality gates failed: {names}")


def check_class_distribution(labels: np.ndarray, min_per_class: int = 20,
                             max_ratio: float = 40.0) -> Check:
    """Check that every class is learnable and flag extreme imbalance.

    Too few samples in a class is fatal — the model cannot learn it. A high
    imbalance *ratio* is expected in natural image datasets and is handled by
    class weighting, so it is reported as a warning rather than a hard stop.
    """
    uniq, counts = np.unique(labels, return_counts=True)
    imbalanced = counts.max() / max(1, counts.min())
    too_few = counts.min() < min_per_class
    if too_few:
        status = FAIL
    elif imbalanced > max_ratio:
        status = WARN
    else:
        status = PASS
    return Check(
        name="class_distribution",
        status=status,
        detail=(
            f"{len(uniq)} classes present; min={counts.min()} max={counts.max()} "
            f"imbalance ratio={imbalanced:.1f}x (warn above {max_ratio}x, "
            f"fail below {min_per_class} samples/class)"
        ),
        value={"n_classes": int(len(uniq)), "min": int(counts.min()), "max": int(counts.max()),
               "imbalance_ratio": float(imbalanced)},
        threshold={"min_per_class": min_per_class, "max_ratio": max_ratio},
    )


def check_image_integrity(widths: np.ndarray, heights: np.ndarray,
                          min_size: int = 32) -> Check:
    ok = bool((widths >= min_size).all() and (heights >= min_size).all())
    return Check(
        name="image_integrity",
        status=PASS if ok else FAIL,
        detail=f"min width={int(widths.min())}, min height={int(heights.min())} (min {min_size})",
        value={"min_width": int(widths.min()), "min_height": int(heights.min())},
        threshold={"min_size": min_size},
    )


def check_duplicate_images(phash_distances: np.ndarray, threshold: int = 6,
                           max_rate: float = 0.05) -> Check:
    """Fraction of rows that have another row within `threshold` Hamming bits."""
    n = int(phash_distances.shape[0])
    dup = int((phash_distances <= threshold).sum())
    rate = dup / max(1, n)
    ok = rate <= max_rate
    return Check(
        name="duplicate_images",
        status=PASS if ok else (WARN if rate <= max_rate * 2 else FAIL),
        detail=f"{dup}/{n} rows have a near-duplicate within {threshold} bits ({rate:.2%})",
        value={"n_duplicate_rows": dup, "rate": float(rate)},
        threshold={"hamming": threshold, "max_rate": max_rate},
    )


def check_label_leakage(train_hashes: np.ndarray, test_hashes: np.ndarray,
                        threshold: int = 6, max_rate: float = 0.10) -> Check:
    """Fraction of test rows that match a training row (train/test leakage)."""
    n_test = int(test_hashes.shape[0])
    if n_test == 0 or train_hashes.size == 0:
        return Check("label_leakage", PASS, "no test rows to compare")
    leaked = int((nearest_duplicate_mask(train_hashes, test_hashes, threshold)).sum())
    rate = leaked / n_test
    ok = rate <= max_rate
    return Check(
        name="label_leakage",
        status=PASS if ok else WARN,
        detail=f"{leaked}/{n_test} test rows have a near-duplicate in train ({rate:.2%})",
        value={"n_leaked_test_rows": leaked, "rate": float(rate)},
        threshold={"hamming": threshold, "max_rate": max_rate},
    )


def check_weather_completeness(df: Any, required_cols: list[str],
                               max_missing: float = 0.05) -> Check:
    missing = {}
    for col in required_cols:
        if col in df.columns:
            frac = float(df[col].isna().mean())
            if frac > 0:
                missing[col] = round(frac, 4)
        else:
            missing[col] = 1.0
    worst = max(missing.values()) if missing else 0.0
    ok = worst <= max_missing
    return Check(
        name="weather_completeness",
        status=PASS if ok else (WARN if worst <= max_missing * 2 else FAIL),
        detail=f"worst missing rate {worst:.2%} across {len(required_cols)} required variables",
        value=missing,
        threshold={"max_missing": max_missing},
    )


def nearest_duplicate_mask(train_hashes: np.ndarray, test_hashes: np.ndarray,
                            threshold: int = 6, chunk: int = 256) -> np.ndarray:
    """Boolean mask: does each test hash match any train hash within `threshold`?"""
    tr = np.asarray(train_hashes, dtype=np.uint64)
    te = np.asarray(test_hashes, dtype=np.uint64)
    out = np.zeros(te.shape[0], dtype=bool)
    if tr.size == 0 or te.size == 0:
        return out
    for start in range(0, te.shape[0], chunk):
        block = te[start:start + chunk, None]
        xor = np.bitwise_xor(block, tr[None, :])
        dist = np.bitwise_count(xor).min(axis=1)
        out[start:start + chunk] = dist <= threshold
    return out


def within_split_duplicates(hashes: np.ndarray, threshold: int = 6,
                            chunk: int = 256) -> np.ndarray:
    """Boolean mask of rows that have a near-duplicate *elsewhere in the same split*."""
    h = np.asarray(hashes, dtype=np.uint64)
    out = np.zeros(h.shape[0], dtype=bool)
    if h.size == 0:
        return out
    for start in range(0, h.shape[0], chunk):
        block = h[start:start + chunk, None]
        dist = np.bitwise_count(np.bitwise_xor(block, h[None, :]))
        rows = np.arange(dist.shape[0])
        dist[rows, start + rows] = 64  # exclude the self-match
        out[start:start + chunk] = dist.min(axis=1) <= threshold
    return out
