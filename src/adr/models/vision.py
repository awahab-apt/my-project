"""Vision models: zoo, hierarchical evaluation and probability calibration.

Three evaluation axes are reported because they answer three different
questions an extension officer actually asks:
  * 38-class   — "which disease is this?"
  * 14-crop    — "which crop is this?" (and therefore which extension advice)
  * binary     — "is this plant diseased at all?" (the triage decision)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..data.classes import CROP_INDEX, CROP_NAMES, CROP_OF, CLASS_NAMES, is_diseased

try:
    from lightgbm import LGBMClassifier
    _HAVE_LGBM = True
except Exception:  # pragma: no cover
    _HAVE_LGBM = False


@dataclass
class ModelSpec:
    name: str
    factory: Callable[[], Any]
    family: str
    calibrated: bool = True
    supports_shap: bool = False


def build_zoo(cfg) -> list[ModelSpec]:
    """Candidate models, weakest-first, all returning class probabilities."""
    v = cfg.vision
    zoo: list[ModelSpec] = [
        ModelSpec(
            name="logreg",
            family="linear",
            factory=lambda: Pipeline([
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(
                    max_iter=200, C=2.0, class_weight="balanced",
                    solver="lbfgs", n_jobs=-1, random_state=v.seed,
                )),
            ]),
        ),
        ModelSpec(
            name="random_forest",
            family="bagging",
            factory=lambda: RandomForestClassifier(
                n_estimators=150, class_weight="balanced",
                n_jobs=v.n_jobs, random_state=v.seed, min_samples_leaf=2,
            ),
        ),
        ModelSpec(
            name="extra_trees",
            family="bagging",
            factory=lambda: ExtraTreesClassifier(
                n_estimators=150, class_weight="balanced",
                n_jobs=v.n_jobs, random_state=v.seed, min_samples_leaf=2,
            ),
        ),
    ]
    if _HAVE_LGBM:
        zoo.append(ModelSpec(
            name="lightgbm",
            family="boosting",
            supports_shap=True,
            factory=lambda: LGBMClassifier(
                objective="multiclass", n_estimators=v.lgbm_estimators,
                learning_rate=v.lgbm_learning_rate, num_leaves=v.lgbm_num_leaves,
                min_child_samples=v.lgbm_min_child_samples,
                subsample=v.lgbm_subsample, subsample_freq=v.lgbm_subsample_freq,
                colsample_bytree=v.lgbm_colsample_bytree, reg_lambda=v.lgbm_reg_lambda,
                max_bin=v.lgbm_max_bin, class_weight="balanced",
                n_jobs=v.n_jobs, random_state=v.seed, verbose=-1,
            ),
        ))
    return zoo


def fit_with_early_stopping(model: Any, X: Any, y: Any, X_val: Any, y_val: Any,
                            rounds: int = 40) -> Any:
    """Fit a boosting model, stopping when the validation score plateaus.

    The validation split is used for model development (early stopping and
    selection); the held-out test split is never touched during fitting.
    """
    if not _HAVE_LGBM or not isinstance(model, LGBMClassifier):
        model.fit(X, y)
        return model
    import lightgbm as lgb

    model.fit(
        X, y,
        eval_set=[(X_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(rounds, verbose=False), lgb.log_evaluation(0)],
    )
    return model


# --------------------------------------------------------------------- metrics
def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Standard ECE with equal-width confidence bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if not mask.any():
            continue
        ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def crop_probabilities(probs: np.ndarray) -> np.ndarray:
    """Aggregate class probabilities into crop-level probabilities."""
    out = np.zeros((probs.shape[0], len(CROP_NAMES)), dtype=np.float64)
    for cls_idx, cls in enumerate(CLASS_NAMES):
        out[:, CROP_INDEX[CROP_OF[cls]]] += probs[:, cls_idx]
    return out


def diseased_scores(probs: np.ndarray) -> np.ndarray:
    """Probability mass that the leaf carries any disease."""
    mask = np.array([is_diseased(c) for c in CLASS_NAMES], dtype=bool)
    return probs[:, mask].sum(axis=1)


def align_to_label_space(probs: np.ndarray, model: Any,
                         n_classes: int | None = None) -> np.ndarray:
    """Re-index a model's probability columns onto the canonical label space.

    ``predict_proba`` returns one column per class the model actually saw, in
    ``model.classes_`` order. Mapping that onto the full 38-class label space
    explicitly means a class absent from the training data scores zero instead
    of silently shifting every other column.
    """
    classes = np.asarray(getattr(model, "classes_", []), dtype=int)
    total = n_classes or (int(classes.max()) + 1 if classes.size else probs.shape[1])
    aligned = np.zeros((probs.shape[0], total), dtype=np.float64)
    if classes.size:
        aligned[:, classes] = probs
    else:
        aligned[:, :probs.shape[1]] = probs
    return aligned


def evaluate_model(
    probs: np.ndarray,
    y_cls: np.ndarray,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Full hierarchical evaluation of a probability matrix."""
    names = class_names or CLASS_NAMES
    pred = probs.argmax(axis=1)
    y_crop = np.array([CROP_INDEX[CROP_OF[names[i]]] for i in y_cls])
    crop_probs = crop_probabilities(probs)
    crop_pred = crop_probs.argmax(axis=1)
    y_bin = np.array([0 if not is_diseased(names[i]) else 1 for i in y_cls])
    bin_score = diseased_scores(probs)
    bin_pred = (bin_score >= 0.5).astype(int)

    per_class_f1 = f1_score(y_cls, pred, average=None, labels=list(range(len(names))), zero_division=0)
    per_class = {
        names[i]: {
            "f1": float(per_class_f1[i]),
            "support": int((y_cls == i).sum()),
            "precision": float(_safe_div(np.sum((pred == i) & (y_cls == i)), np.sum(pred == i))),
            "recall": float(_safe_div(np.sum((pred == i) & (y_cls == i)), np.sum(y_cls == i))),
        }
        for i in range(len(names))
    }
    try:
        # AUC is rank-based, so the positive-class score does not need to be a
        # normalised probability; sklearn's normalisation warning is not meaningful here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            auc = float(roc_auc_score(y_bin, bin_score))
    except Exception:
        auc = float("nan")

    top3 = float(np.mean([names[i] in [names[j] for j in np.argsort(row)[::-1][:3]]
                          for i, row in zip(y_cls, probs)]))

    return {
        "accuracy_38class": float(accuracy_score(y_cls, pred)),
        "macro_f1_38class": float(f1_score(y_cls, pred, average="macro", zero_division=0)),
        "weighted_f1_38class": float(f1_score(y_cls, pred, average="weighted", zero_division=0)),
        "balanced_accuracy_38class": float(balanced_accuracy_score(y_cls, pred)),
        "top3_accuracy_38class": top3,
        "accuracy_14crop": float(accuracy_score(y_crop, crop_pred)),
        "macro_f1_14crop": float(f1_score(y_crop, crop_pred, average="macro", zero_division=0)),
        "accuracy_diseased_binary": float(accuracy_score(y_bin, bin_pred)),
        "f1_diseased_binary": float(f1_score(y_bin, bin_pred, zero_division=0)),
        "auc_diseased_binary": auc,
        "log_loss": float(log_loss(y_cls, probs, labels=list(range(len(names))))),
        "expected_calibration_error": expected_calibration_error(probs, y_cls),
        "mean_confidence": float(probs.max(axis=1).mean()),
        "per_class": per_class,
    }


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


# ----------------------------------------------------------------- calibration
class TemperatureScaler:
    """Single-parameter temperature scaling for multiclass probability vectors.

    Tree ensembles are typically over-confident; one temperature fitted on a
    held-out split fixes most of it without touching the model.
    """

    def __init__(self) -> None:
        self.temperature_: float = 1.0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "TemperatureScaler":
        logp = np.log(np.clip(probs, 1e-12, 1.0))

        def nll(temp: float) -> float:
            scaled = logp / max(temp, 1e-3)
            scaled -= scaled.max(axis=1, keepdims=True)
            expd = np.exp(scaled)
            p = expd / expd.sum(axis=1, keepdims=True)
            return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))

        res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
        self.temperature_ = float(res.x)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        logp = np.log(np.clip(probs, 1e-12, 1.0)) / max(self.temperature_, 1e-3)
        logp -= logp.max(axis=1, keepdims=True)
        expd = np.exp(logp)
        return expd / expd.sum(axis=1, keepdims=True)

    def fit_transform(self, probs: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.fit(probs, y).transform(probs)


@dataclass
class SelectionResult:
    best_name: str
    leaderboard: list[dict[str, Any]] = field(default_factory=list)
    fitted: dict[str, Any] = field(default_factory=dict)
    scalers: dict[str, TemperatureScaler] = field(default_factory=dict)
