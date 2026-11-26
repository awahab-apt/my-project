"""Stage 1 — feature extraction and dataset audit.

Streams the PlantVillage parquet shards, extracts the engineered feature vector
and a 64-bit perceptual hash per image, then runs the data-quality gates.
Results are cached to ``data/processed`` so downstream stages are fast and
deterministic.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import Config, load_config
from ..data import quality as qc
from ..data.classes import CLASS_NAMES
from ..data.images import iter_shard
from ..data.sources import Provenance
from ..features.image_features import ImageFeatureExtractor, perceptual_hash
from ..utils import append_run_record, get_logger, set_seed, setup_logging, write_json

log = get_logger("adr.train.extract")


def _worker(payload: tuple[bytes, dict[str, Any]]) -> tuple[np.ndarray, int, int, int]:
    """Compute features + perceptual hash + dimensions for one image."""
    raw, params = payload
    img = Image.open(io.BytesIO(raw))
    width, height = img.size
    ex = ImageFeatureExtractor(**params)
    feats = ex.transform_one(img)
    phash = perceptual_hash(img)
    return feats, phash, width, height


def extract_shard(
    shard: Path,
    extractor: ImageFeatureExtractor,
    n_jobs: int,
    batch_size: int = 2000,
    limit: int | None = None,
) -> dict[str, np.ndarray]:
    """Stream one shard and return features, hashes, labels, paths and dims."""
    from concurrent.futures import ProcessPoolExecutor

    params = extractor._params()
    feats: list[np.ndarray] = []
    hashes: list[int] = []
    labels: list[int] = []
    paths: list[str] = []
    widths: list[int] = []
    heights: list[int] = []
    buf: list[bytes] = []
    buf_meta: list[tuple[int, str]] = []

    # One persistent pool for the whole shard: recreating it per batch costs
    # more in process startup than the work itself.
    pool = ProcessPoolExecutor(max_workers=n_jobs) if n_jobs > 1 else None

    def flush() -> None:
        if not buf:
            return
        payloads = [(b, params) for b in buf]
        results = (list(pool.map(_worker, payloads, chunksize=32)) if pool
                   else [_worker(p) for p in payloads])
        for (f, h, w, ht), (label, rel) in zip(results, buf_meta):
            feats.append(f)
            hashes.append(h)
            widths.append(w)
            heights.append(ht)
            labels.append(label)
            paths.append(rel)
        buf.clear()
        buf_meta.clear()

    try:
        seen = 0
        for raw, label, rel in iter_shard(shard):
            buf.append(raw)
            buf_meta.append((label, f"{shard.stem}:{rel}"))
            seen += 1
            if len(buf) >= batch_size:
                flush()
                log.info("  %s: %d images extracted", shard.stem, seen)
            if limit and seen >= limit:
                break
        flush()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return {
        "X": np.vstack(feats).astype(np.float32),
        "phash": np.asarray(hashes, dtype=np.uint64),
        "y": np.asarray(labels, dtype=np.int16),
        "paths": np.asarray(paths),
        "width": np.asarray(widths, dtype=np.int32),
        "height": np.asarray(heights, dtype=np.int32),
    }


def run(cfg: Config, limit: int | None = None, force: bool = False) -> dict[str, Any]:
    set_seed(cfg.vision.seed)
    processed = cfg.paths.data_processed
    processed.mkdir(parents=True, exist_ok=True)
    cache = processed / "pv_features.npz"

    if cache.exists() and not force:
        log.info("Reusing cached features at %s", cache)
        data = np.load(cache, allow_pickle=True)
        out = {k: data[k] for k in data.files}
    else:
        raw_dir = Path(cfg.paths.data_raw)
        shards = {
            "train": [raw_dir / "pv_train_0.parquet", raw_dir / "pv_train_1.parquet"],
            "test": [raw_dir / "pv_test.parquet"],
        }
        extractor = ImageFeatureExtractor(
            image_size=cfg.vision.image_size, h_bins=cfg.vision.h_bins,
            s_bins=cfg.vision.s_bins, v_bins=cfg.vision.v_bins,
            rgb_bins=cfg.vision.rgb_bins, spatial_grid=cfg.vision.spatial_grid,
            texture_bins=cfg.vision.texture_bins, lbp_bins=cfg.vision.lbp_bins,
        )
        shard_cache_dir = cfg.paths.data_processed / "shards"
        shard_cache_dir.mkdir(parents=True, exist_ok=True)
        # Shard caches are keyed by the feature parameters, so changing the
        # extractor automatically invalidates them instead of silently reusing
        # features that were computed with different settings.
        param_hash = hashlib.sha1(
            json.dumps(extractor._params(), sort_keys=True).encode()
        ).hexdigest()[:8]
        parts: dict[str, list[np.ndarray]] = {}
        for split, files in shards.items():
            feats, hashes, ys, paths = [], [], [], []
            widths, heights = [], []
            for f in files:
                suffix = f"_limit{limit}" if limit else ""
                shard_cache = shard_cache_dir / f"{f.stem}__{param_hash}{suffix}.npz"
                legacy_cache = shard_cache_dir / f"{f.stem}{suffix}.npz"
                if not shard_cache.exists() and legacy_cache.exists():
                    legacy = np.load(legacy_cache, allow_pickle=True)
                    if legacy["X"].shape[1] == extractor.n_features:
                        # Adopt a cache produced with the same feature width.
                        legacy_cache.replace(shard_cache)
                        shard_cache = legacy_cache
                if shard_cache.exists():
                    log.info("Reusing cached shard features: %s", shard_cache.name)
                    blob = np.load(shard_cache, allow_pickle=True)
                    part = {k: blob[k] for k in blob.files}
                else:
                    if not f.exists():
                        raise FileNotFoundError(
                            f"Missing raw shard {f}; run `make download` first"
                        )
                    t0 = time.perf_counter()
                    part = extract_shard(f, extractor, cfg.vision.n_jobs, limit=limit)
                    log.info("%s/%s extracted in %.1fs", split, f.name, time.perf_counter() - t0)
                    np.savez_compressed(shard_cache, **part)
                feats.append(part["X"]); hashes.append(part["phash"]); ys.append(part["y"])
                paths.append(part["paths"]); widths.append(part["width"]); heights.append(part["height"])
            parts[split] = {
                "X": np.vstack(feats), "phash": np.concatenate(hashes),
                "y": np.concatenate(ys), "paths": np.concatenate(paths),
                "width": np.concatenate(widths), "height": np.concatenate(heights),
            }
        out = {
            "X_train": parts["train"]["X"], "y_train": parts["train"]["y"],
            "phash_train": parts["train"]["phash"], "paths_train": parts["train"]["paths"],
            "width_train": parts["train"]["width"], "height_train": parts["train"]["height"],
            "X_test": parts["test"]["X"], "y_test": parts["test"]["y"],
            "phash_test": parts["test"]["phash"], "paths_test": parts["test"]["paths"],
            "width_test": parts["test"]["width"], "height_test": parts["test"]["height"],
        }
        np.savez_compressed(cache, **out)
        log.info("Feature cache written: %s (%.1f MB)", cache, cache.stat().st_size / 1e6)

    # ---------------------------------------------------------- quality gates
    report = qc.QualityReport()
    report.checks.append(qc.check_class_distribution(out["y_train"]))
    report.checks.append(qc.check_class_distribution(out["y_test"], min_per_class=10))
    report.checks.append(qc.check_image_integrity(out["width_train"], out["height_train"]))

    train_dup = qc.within_split_duplicates(out["phash_train"], threshold=cfg.vision.phash_duplicate_threshold)
    report.checks.append(qc.Check(
        name="train_internal_duplicates",
        status=qc.PASS if train_dup.mean() <= 0.10 else qc.WARN,
        detail=f"{int(train_dup.sum())}/{len(train_dup)} training rows have a near-duplicate "
               f"({train_dup.mean():.2%}) at Hamming <= {cfg.vision.phash_duplicate_threshold}",
        value={"n": int(train_dup.sum()), "rate": float(train_dup.mean())},
        threshold={"hamming": cfg.vision.phash_duplicate_threshold, "max_rate": 0.10},
    ))

    leak_mask = qc.nearest_duplicate_mask(out["phash_train"], out["phash_test"],
                                           threshold=cfg.vision.phash_duplicate_threshold)
    report.checks.append(qc.Check(
        name="train_test_leakage",
        status=qc.PASS if leak_mask.mean() <= 0.05 else qc.WARN,
        detail=f"{int(leak_mask.sum())}/{len(leak_mask)} test rows match a training row "
               f"within {cfg.vision.phash_duplicate_threshold} bits ({leak_mask.mean():.2%})",
        value={"n_leaked": int(leak_mask.sum()), "rate": float(leak_mask.mean())},
        threshold={"hamming": cfg.vision.phash_duplicate_threshold, "max_rate": 0.05},
    ))

    report.save(cfg.paths.artifacts / "quality" / "dataset_quality_report.json")
    np.save(cfg.paths.data_processed / "leak_mask_test.npy", leak_mask)
    np.save(cfg.paths.data_processed / "train_duplicate_mask.npy", train_dup)

    summary = {
        "n_train": int(out["X_train"].shape[0]),
        "n_test": int(out["X_test"].shape[0]),
        "n_features": int(out["X_train"].shape[1]),
        "n_classes": int(len(np.unique(out["y_train"]))),
        "leaked_test_rows": int(leak_mask.sum()),
        "leak_rate": float(leak_mask.mean()),
        "quality": report.to_dict()["overall"],
    }
    log.info("Extraction summary: %s", summary)
    append_run_record(cfg.paths.artifacts, _record(cfg, summary))
    write_json(cfg.paths.artifacts / "quality" / "extraction_summary.json", summary)
    return summary


def _record(cfg: Config, metrics: dict[str, Any]):
    from ..utils import RunRecord, git_sha
    return RunRecord(
        stage="extract_features", started_at=time.time(), metrics=metrics,
        params={"image_size": cfg.vision.image_size, "seed": cfg.vision.seed},
        git_sha=git_sha(), seed=cfg.vision.seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract PlantVillage features")
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None, help="limit images per shard (smoke test)")
    parser.add_argument("--force", action="store_true", help="recompute even if cache exists")
    args = parser.parse_args()
    cfg = load_config(args.config)
    setup_logging(logfile=cfg.paths.logs / "extract_features.log")
    run(cfg, limit=args.limit, force=args.force)


if __name__ == "__main__":
    main()
