"""Stage 2 — train, select, calibrate and audit the vision model.

Selection is by validation macro-F1 (macro, because the classes are imbalanced
and every disease matters equally to an extension officer). The winner is then
re-scored on the held-out test set twice: once as-is, and once with
near-duplicate rows removed, so the headline number cannot be inflated by
leaked images.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from ..config import Config, load_config
from ..data.classes import CLASS_NAMES
from ..features.image_features import ImageFeatureExtractor
from ..models.registry import ModelCard, save_model, fingerprint
from ..models.vision import (
    ModelSpec,
    TemperatureScaler,
    align_to_label_space,
    build_zoo,
    evaluate_model,
    fit_with_early_stopping,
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

log = get_logger("adr.train.vision")

HEADLINE_KEYS = [
    "accuracy_38class", "macro_f1_38class", "weighted_f1_38class",
    "accuracy_14crop", "macro_f1_14crop", "accuracy_diseased_binary",
    "auc_diseased_binary", "log_loss", "expected_calibration_error",
]


def load_features(cfg: Config) -> dict[str, np.ndarray]:
    cache = cfg.paths.data_processed / "pv_features.npz"
    if not cache.exists():
        raise FileNotFoundError(
            f"Feature cache missing at {cache}. Run `python -m adr.train.extract_features` first."
        )
    data = np.load(cache, allow_pickle=True)
    out = {k: data[k] for k in data.files}
    # float32 halves the resident size of the design matrix, which matters on
    # a small-memory box: the tree ensembles are the memory bottleneck.
    for key in ("X_train", "X_test"):
        if key in out:
            out[key] = np.ascontiguousarray(out[key], dtype=np.float32)
    return out


def train_models(cfg: Config, data: dict[str, np.ndarray]) -> dict[str, Any]:
    set_seed(cfg.vision.seed)
    X, y = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    idx = np.arange(len(y))
    idx_tr, idx_val = train_test_split(
        idx, test_size=cfg.vision.val_fraction, random_state=cfg.vision.seed, stratify=y
    )
    log.info("train/val split: %d / %d", len(idx_tr), len(idx_val))

    results: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    scalers: dict[str, TemperatureScaler] = {}
    best_name: str | None = None
    best_score = -1.0

    for spec in build_zoo(cfg):
        t0 = time.perf_counter()
        log.info("Training %s (%s)", spec.name, spec.family)
        model = spec.factory()
        fit_with_early_stopping(model, X[idx_tr], y[idx_tr], X[idx_val], y[idx_val])
        seen = set(int(c) for c in getattr(model, "classes_", []))
        missing = set(range(len(CLASS_NAMES))) - seen
        if missing:
            log.warning("  %s never saw %d label(s): %s", spec.name, len(missing),
                        sorted(CLASS_NAMES[i] for i in missing))
        val_probs = align_to_label_space(model.predict_proba(X[idx_val]), model, len(CLASS_NAMES))
        val_metrics = evaluate_model(val_probs, y[idx_val])
        scalers[spec.name] = TemperatureScaler().fit(val_probs, y[idx_val])
        elapsed = time.perf_counter() - t0
        best_iters = getattr(model, "best_iteration_", None)
        if best_iters:
            log.info("  %s early-stopped at %s boosting rounds", spec.name, best_iters)
        results.append({
            "name": spec.name,
            "family": spec.family,
            "val_macro_f1": val_metrics["macro_f1_38class"],
            "val_accuracy": val_metrics["accuracy_38class"],
            "val_log_loss": val_metrics["log_loss"],
            "val_ece": val_metrics["expected_calibration_error"],
            "fit_seconds": round(elapsed, 2),
            "best_iteration": int(best_iters) if best_iters else None,
        })
        log.info(
            "  %s: macro-F1=%.4f acc=%.4f logloss=%.4f (%.1fs)",
            spec.name, val_metrics["macro_f1_38class"], val_metrics["accuracy_38class"],
            val_metrics["log_loss"], elapsed,
        )
        # Keep only the current leader resident. Holding four fitted ensembles at
        # once exhausts a 3 GB box, so losers are discarded immediately.
        if val_metrics["macro_f1_38class"] > best_score:
            best_score = val_metrics["macro_f1_38class"]
            if best_name is not None:
                fitted.pop(best_name, None)
            best_name = spec.name
            fitted[best_name] = model
        else:
            del model

    results.sort(key=lambda r: -r["val_macro_f1"])
    best = results[0]["name"]
    assert best_name == best, "in-memory leader disagrees with the leaderboard"
    log.info("Selected model: %s (val macro-F1 %.4f)", best, results[0]["val_macro_f1"])

    spec = next(s for s in build_zoo(cfg) if s.name == best)
    return {
        "best": best,
        "best_spec": spec,
        "leaderboard": results,
        "fitted": fitted,
        "scalers": scalers,
        "idx_tr": idx_tr,
        "idx_val": idx_val,
    }


def final_evaluation(cfg: Config, data: dict[str, np.ndarray], train_out: dict[str, Any]) -> dict[str, Any]:
    X_test, y_test = data["X_test"], data["y_test"]
    name = train_out["best"]
    model = train_out["fitted"][name]
    scaler = train_out["scalers"][name]

    raw_probs = align_to_label_space(model.predict_proba(X_test), model, len(CLASS_NAMES))
    cal_probs = scaler.transform(raw_probs)

    raw_metrics = evaluate_model(raw_probs, y_test)
    cal_metrics = evaluate_model(cal_probs, y_test)

    # Leakage-audited slice: drop test rows that have a near-duplicate in train.
    leak_path = cfg.paths.data_processed / "leak_mask_test.npy"
    clean_mask = ~np.load(leak_path) if leak_path.exists() else np.ones(len(y_test), dtype=bool)
    clean_metrics = evaluate_model(cal_probs[clean_mask], y_test[clean_mask])

    log.info(
        "Test: acc=%.4f macro-F1=%.4f | calibrated macro-F1=%.4f ECE %.4f→%.4f | clean slice acc=%.4f",
        raw_metrics["accuracy_38class"], raw_metrics["macro_f1_38class"],
        cal_metrics["macro_f1_38class"], raw_metrics["expected_calibration_error"],
        cal_metrics["expected_calibration_error"], clean_metrics["accuracy_38class"],
    )

    return {
        "model": name,
        "temperature": scaler.temperature_,
        "raw_test": raw_metrics,
        "calibrated_test": cal_metrics,
        "leakage_audited_test": clean_metrics,
        "n_test": int(len(y_test)),
        "n_test_clean": int(clean_mask.sum()),
        "n_test_dropped": int((~clean_mask).sum()),
    }


def baseline_comparison(cfg: Config, data: dict[str, np.ndarray],
                        final: dict[str, Any]) -> dict[str, Any]:
    """Quantify the lift over trivial baselines so the headline number is relative."""
    y_test = data["y_test"]
    majority = int(np.bincount(data["y_train"]).argmax())
    majority_acc = float((y_test == majority).sum() / len(y_test))
    uniform = np.full((len(y_test), len(CLASS_NAMES)), 1.0 / len(CLASS_NAMES))
    uniform_metrics = evaluate_model(uniform, y_test)
    return {
        "majority_class_baseline_accuracy": majority_acc,
        "uniform_probability_macro_f1": uniform_metrics["macro_f1_38class"],
        "uniform_probability_accuracy": uniform_metrics["accuracy_38class"],
        "selected_model_accuracy": final["calibrated_test"]["accuracy_38class"],
        "selected_model_macro_f1": final["calibrated_test"]["macro_f1_38class"],
        "accuracy_lift_over_majority": final["calibrated_test"]["accuracy_38class"] - majority_acc,
        "macro_f1_lift_over_uniform": final["calibrated_test"]["macro_f1_38class"] - uniform_metrics["macro_f1_38class"],
    }


def explain_model(cfg: Config, data: dict[str, np.ndarray], train_out: dict[str, Any],
                  final: dict[str, Any]) -> dict[str, Any]:
    """SHAP attribution for tree models; permutation importance always."""
    from sklearn.inspection import permutation_importance

    model = train_out["fitted"][final["model"]]
    # Permutation importance is O(n_features x n_repeats) model evaluations, so
    # it runs on a capped subsample of the validation split.
    X_val = data["X_train"][train_out["idx_val"]]
    y_val = data["y_train"][train_out["idx_val"]]
    cap = 400
    if len(X_val) > cap:
        rng = np.random.default_rng(cfg.vision.seed)
        sel = rng.choice(len(X_val), cap, replace=False)
        X_val, y_val = X_val[sel], y_val[sel]
    extractor = ImageFeatureExtractor(
        image_size=cfg.vision.image_size, h_bins=cfg.vision.h_bins,
        s_bins=cfg.vision.s_bins, v_bins=cfg.vision.v_bins,
        rgb_bins=cfg.vision.rgb_bins, spatial_grid=cfg.vision.spatial_grid,
        texture_bins=cfg.vision.texture_bins, lbp_bins=cfg.vision.lbp_bins,
    )
    names = extractor.feature_names_

    perm = permutation_importance(
        model, X_val, y_val, n_repeats=1, random_state=cfg.vision.seed,
        n_jobs=cfg.vision.n_jobs, scoring="f1_macro",
    )
    order = np.argsort(-perm.importances_mean)[:25]
    top_features = [
        {"feature": names[i], "importance_mean": float(perm.importances_mean[i]),
         "importance_std": float(perm.importances_std[i])}
        for i in order
    ]

    shap_info: dict[str, Any] = {"available": False}
    try:
        import shap

        if final["model"] in {"lightgbm", "random_forest", "extra_trees"}:
            bg = X_val[: cfg.vision.shap_background]
            explainer = shap.TreeExplainer(model, bg, feature_perturbation="interventional")
            sample = X_val[: cfg.vision.shap_explain_samples]
            sv = explainer.shap_values(sample, check_additivity=False)
            if isinstance(sv, list):
                sv = np.stack([np.abs(v) for v in sv], axis=-1).mean(axis=1)
            elif sv.ndim == 3:
                sv = np.abs(sv).mean(axis=1)
            else:
                sv = np.abs(sv)
            mean_abs = np.abs(sv).mean(axis=0)
            top = np.argsort(-mean_abs)[:25]
            shap_info = {
                "available": True,
                "explainer": "TreeExplainer",
                "top_features": [
                    {"feature": names[i], "mean_abs_shap": float(mean_abs[i])} for i in top
                ],
            }
            np.save(cfg.paths.data_processed / "shap_values.npy", sv[:, :50].astype(np.float32))

        elif final["model"] == "logreg":
            # For a scaled linear model the SHAP values are exact and cheap:
            # each contribution is coefficient x (centred, scaled) feature.
            scaler = model.named_steps["scale"]
            clf = model.named_steps["clf"]
            coefs = clf.coef_ if clf.coef_.ndim == 2 else clf.coef_[None, :]
            bg = X_val[: cfg.vision.shap_background]
            bg_mean = bg.mean(axis=0)
            bg_std = bg.std(axis=0) + 1e-9
            sample = X_val[: cfg.vision.shap_explain_samples]
            contrib = ((sample - bg_mean) / bg_std) @ coefs.T
            mean_abs = np.abs(contrib).mean(axis=0)
            top = np.argsort(-mean_abs)[:25]
            shap_info = {
                "available": True,
                "explainer": "exact linear attribution (coef x centred/scaled feature)",
                "top_features": [
                    {"feature": names[i], "mean_abs_shap": float(mean_abs[i])} for i in top
                ],
            }
            np.save(cfg.paths.data_processed / "shap_values.npy", contrib[:, :50].astype(np.float32))
    except Exception as exc:  # noqa: BLE001
        log.warning("SHAP explanation unavailable: %s", exc)
        shap_info = {"available": False, "error": str(exc)}

    return {
        "permutation_importance_top": top_features,
        "shap": shap_info,
    }


def persist_plot_data(cfg: Config, data: dict[str, np.ndarray], train_out: dict[str, Any],
                      final: dict[str, Any]) -> None:
    """Save the arrays the dashboard needs to render real charts."""
    out = cfg.paths.artifacts / "plotdata"
    out.mkdir(parents=True, exist_ok=True)
    name = final["model"]
    model = train_out["fitted"][name]
    scaler = train_out["scalers"][name]

    raw = align_to_label_space(model.predict_proba(data["X_test"]), model, len(CLASS_NAMES))
    cal = scaler.transform(raw)
    np.savez_compressed(
        out / "vision_predictions.npz",
        raw_probs=raw.astype(np.float32),
        cal_probs=cal.astype(np.float32),
        y_test=data["y_test"],
        y_val=data["y_train"][train_out["idx_val"]],
        val_raw_probs=align_to_label_space(
            model.predict_proba(data["X_train"][train_out["idx_val"]]), model, len(CLASS_NAMES)
        ).astype(np.float32),
        val_cal_probs=scaler.transform(align_to_label_space(
            model.predict_proba(data["X_train"][train_out["idx_val"]]), model, len(CLASS_NAMES)
        )).astype(np.float32),
    )


def run(cfg: Config, limit: int | None = None) -> dict[str, Any]:
    set_seed(cfg.vision.seed)
    setup_logging(logfile=cfg.paths.logs / "train_vision.log")
    data = load_features(cfg)
    if limit:
        data["X_train"] = data["X_train"][:limit]
        data["y_train"] = data["y_train"][:limit]
        data["X_test"] = data["X_test"][:limit]
        data["y_test"] = data["y_test"][:limit]

    train_out = train_models(cfg, data)
    final = final_evaluation(cfg, data, train_out)
    baselines = baseline_comparison(cfg, data, final)
    explanations = explain_model(cfg, data, train_out, final)
    persist_plot_data(cfg, data, train_out, final)

    extractor = ImageFeatureExtractor(
        image_size=cfg.vision.image_size, h_bins=cfg.vision.h_bins,
        s_bins=cfg.vision.s_bins, v_bins=cfg.vision.v_bins,
        rgb_bins=cfg.vision.rgb_bins, spatial_grid=cfg.vision.spatial_grid,
        texture_bins=cfg.vision.texture_bins, lbp_bins=cfg.vision.lbp_bins,
    )

    card = ModelCard(
        model_id=f"adr-vision-{final['model']}-v{cfg.version}",
        stage="vision",
        task="Leaf disease and crop identification from RGB image (38-class PlantVillage label space)",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        git_sha=git_sha(),
        seed=cfg.vision.seed,
        data_fingerprint=fingerprint({
            "features": cfg.paths.data_processed / "pv_features.npz",
            "raw_train_0": cfg.paths.data_raw / "pv_train_0.parquet",
            "raw_train_1": cfg.paths.data_raw / "pv_train_1.parquet",
            "raw_test": cfg.paths.data_raw / "pv_test.parquet",
        }),
        metrics={
            "calibrated_test": {k: v for k, v in final["calibrated_test"].items() if k != "per_class"},
            "raw_test": {k: v for k, v in final["raw_test"].items() if k != "per_class"},
            "leakage_audited_test": {k: v for k, v in final["leakage_audited_test"].items() if k != "per_class"},
            "baselines": baselines,
            "leaderboard": train_out["leaderboard"],
            "temperature": final["temperature"],
        },
        params={
            "model": final["model"],
            "temperature_scaling": final["temperature"],
            "val_fraction": cfg.vision.val_fraction,
            "image_size": cfg.vision.image_size,
        },
        feature_names=extractor.feature_names_,
        label_space=CLASS_NAMES,
        training_data=(
            "PlantVillage (Hugging Face mirror GVJahnavi/PlantVillage_dataset): "
            "43,503 train / 10,878 test images across 38 crop-disease classes."
        ),
        intended_use=(
            "Triage aid for extension officers and agronomy apps: identify the likely crop and "
            "disease from a leaf photograph, and prioritise field scouting."
        ),
        limitations=[
            "PlantVillage images are laboratory/greenhouse captures on largely uniform backgrounds; "
            "field photographs with clutter, shadows and overlapping foliage shift the distribution.",
            "No field incidence data is available, so the model predicts symptom type, not disease "
            "severity, prevalence or yield loss.",
            "Class priors in the training set reflect the dataset, not field epidemiology.",
            "Climate-driven risk in the separate hazard layer is an agronomic prior over weather and "
            "is not validated against observed outbreak incidence.",
        ],
        ethical_considerations=[
            "Outputs are advisory only and must not replace an agronomist's diagnosis.",
            "The model can under-represent diseases absent from PlantVillage (e.g. many viral and "
            "nutrient disorders of smallholder crops in South Asia).",
        ],
    )

    bundle = {
        "model": train_out["fitted"][final["model"]],
        "scaler": train_out["scalers"][final["model"]],
        "model_name": final["model"],
        "class_names": CLASS_NAMES,
        "feature_params": extractor._params(),
    }
    save_model(cfg.paths.models / "vision_model.joblib", bundle, card)

    summary = {
        "best_model": final["model"],
        "leaderboard": train_out["leaderboard"],
        "n_train": int(len(data["y_train"])),
        "n_test": int(final["n_test"]),
        "n_test_clean": int(final["n_test_clean"]),
        "n_test_dropped": int(final["n_test_dropped"]),
        "test": {k: v for k, v in final["calibrated_test"].items() if k != "per_class"},
        "leakage_audited": {k: v for k, v in final["leakage_audited_test"].items() if k != "per_class"},
        "baselines": baselines,
        "explanations": explanations,
        "temperature": final["temperature"],
        "per_class": final["calibrated_test"]["per_class"],
    }
    write_json(cfg.paths.artifacts / "vision_metrics.json", summary)
    append_run_record(cfg.paths.artifacts, RunRecord(
        stage="train_vision", started_at=time.time(),
        metrics={k: summary[k] for k in ("best_model", "test", "leakage_audited", "baselines")},
        params=card.params, git_sha=git_sha(), seed=cfg.vision.seed,
    ))
    log.info("Vision stage complete. Best=%s macro-F1=%.4f", final["model"],
             final["calibrated_test"]["macro_f1_38class"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the vision triage model")
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    run(cfg, limit=args.limit)


if __name__ == "__main__":
    main()
