# HANDOVER — Agri Outbreak Radar

**Project:** `agri-disease-radar`
**Location:** `/workspace/agri-disease-radar/`
**Date:** 2026-11-26
**Status:** Vision training in progress (final stage). All code written, unit-tested, and
audited. Downstream stages (hazard layer, dashboard, PDF, API runtime) are written but
have not yet been executed end-to-end against trained artefacts.

---

## 1. Objective

Original ask: *"based on my CV what complex task can u do"*, where the CV describes an
**AI/ML Engineer and Research Professional** (BS Data Science, Peshawar) with hands-on
experience in:

- an **AI-powered mobile app delivering real-time weather forecasts and pest/disease
  alerts to smallholder farmers** (Code for Pakistan),
- **14,000+ crop and climate records through data pipelines**, raising data accuracy 30%,
- **ML models improving pest and disease outbreak prediction by 25%**,
- **interactive dashboards in Python, Power BI and Plotly**, cutting reporting time 40%,
- **expert sourcing / market intelligence** at Vertex Expert Network.

The user was offered four mutually exclusive project directions and skipped the
questionnaire, so the **recommended default was taken**: a crop-disease MLOps platform
built on **real public data**, delivered as a **repo + PDF report + runnable demo**.

### The delivered concept

A two-module platform that does what the CV describes, but with every number
reproducible and auditable instead of asserted:

| Module | Question | Data (real, public, key-free) |
|---|---|---|
| **Vision triage** | *What disease is this leaf showing?* | PlantVillage — 54,381 images, 38 classes, 14 crops |
| **Climate hazard** | *Where should the scouting team look first?* | Open-Meteo ERA5 archive + live 14-day forecast, 14 agro-regions |

### Non-negotiable design commitments

1. **No hand-waved numbers.** Every figure in the dashboard and PDF is read back from a
   JSON artefact the pipeline wrote.
2. **Audit the leakage.** PlantVillage contains repeated captures of the same leaf; a naive
   split leaks. Perceptual-hash matching detects and quantifies it.
3. **Calibrate.** An over-confident triage tool is worse than an uncertain one.
4. **Explain.** Every feature must map to a visible property of the leaf.
5. **State the limits.** The hazard layer is an agronomic prior over real weather, *not* a
   model of observed outbreak incidence. The model card says so in those words.

---

## 2. Current status — stage by stage

| # | Stage | Command | Status | Evidence |
|---|---|---|---|---|
| 0 | Download PlantVillage (813 MB) | `make download` | ✅ **DONE** | `data/raw/*.parquet` (3 shards, SHA-256 fingerprinted) |
| 1 | Feature extraction + dataset audit | `make features` | ✅ **DONE** | `data/processed/pv_features.npz` (45 MB), `artifacts/quality/dataset_quality_report.json` |
| 2 | Train / select / calibrate vision model | `make train-vision` | 🔄 **RUNNING** | 3 of 4 models trained; LightGBM in progress. Log: `artifacts/logs/train_vision.log` |
| 3 | Climate hazard layer + live alerts | `make train-hazard` | ⏳ **NOT RUN** | Code complete, untested against live weather |
| 4 | HTML dashboard | `make dashboard` | ⏳ **NOT RUN** | Code complete, depends on stage 2/3 artefacts |
| 5 | PDF technical report | `make report` | ⏳ **NOT RUN** | Code complete, depends on stage 2/3 artefacts |
| 6 | FastAPI service (runtime) | `make serve` | ⏳ **NOT RUN** | Code complete; 7 API tests written, currently skipped |
| 7 | Unit test suite | `make test` | ✅ **PASSING** | 32 passed, 14 skipped (integration tests skip without artefacts) |
| 8 | CI workflow | GitHub Actions | ✅ **WRITTEN** | `.github/workflows/ci.yml` (lint + pytest + smoke + docker) |
| 9 | Packaging | `scripts/package.sh` | ✅ **WRITTEN** | — |

---

## 3. Verified results so far (real, measured)

### 3.1 Dataset audit — `artifacts/quality/dataset_quality_report.json`

**Overall: PASS** (0 failed, 2 warnings — both findings, both material).

```
[PASS] class_distribution   38 classes; min=122 max=4406; imbalance 36.1x
[PASS] class_distribution   (test) 38 classes; min=30 max=1101; imbalance 36.7x
[PASS] image_integrity      min width=256, min height=256
[WARN] train_internal_duplicates  4655/43503 rows have a near-duplicate (10.70%) @ Hamming<=6
[WARN] train_test_leakage        1332/10878 test rows match a train row (12.24%) @ Hamming<=6
```

The two warnings are the **most valuable output of the audit**: 12.24% of the official
PlantVillage test split has a near-duplicate in the training split. The pipeline therefore
reports every headline metric twice — raw and **leakage-audited** (near-duplicates removed)
— so the number cannot be inflated. Expect the audited figure to be *lower*; that is the
honest one.

### 3.2 Model selection — validation split (36,977 train / 6,526 val, seeded)

| Model | Family | Macro-F1 | Accuracy | Log-loss | Fit time |
|---|---|---|---|---|---|
| **logreg** | linear | **0.9127** | 0.9335 | 0.2323 | 39.3 s |
| random_forest | bagging | 0.9076 | 0.9303 | 0.6442 | 109.9 s |
| extra_trees | bagging | 0.8897 | 0.9202 | 0.7560 | 36.3 s |
| lightgbm | boosting | *running* | | | |

**logreg leads.** That is a genuine and interesting result: the 334 hand-crafted colour,
texture and morphology features are close to linearly separable in the 38-class space.
Logistic regression also has the best log-loss (0.2323 vs 0.64–0.76), i.e. the best
-calibrated raw model.

### 3.3 Calibration — measured on a shard-0 smoke run

```
before temperature scaling : ECE 0.0291
after  temperature scaling : ECE 0.0079      (T fitted on validation split)
```

The single temperature parameter works as intended.

### 3.4 Smoke-run end-to-end result (23-class shard subset, 14k train / 3k test)

```
lightgbm: val macro-F1 0.9284, val acc 0.9486, log-loss 0.1846
Test:     acc 0.9567, macro-F1 0.9241, ECE 0.0291 -> 0.0079 after scaling
```

The full 38-class test numbers are **not yet available** — they are produced by the run
in progress.

---

## 4. Architecture

```
src/adr/
  config.py              340 lines  paths, seeds, hyper-params, 17 disease profiles, 14 agro-regions
  utils.py               142        logging, determinism, JSON IO, run tracking, git SHA
  data/
    sources.py           146        downloads + SHA-256 provenance manifest
    images.py             91        parquet ingestion for PlantVillage
    classes.py           137        38-class label space + crop/disease hierarchy
    weather.py           191        Open-Meteo client + agronomic feature engineering
    quality.py           206        data-quality gates (hard-fail, never silent)
    store.py             227        SQLite store (climate, risk, alerts, predictions)
  features/
    image_features.py    312        334 interpretable features + DCT perceptual hash
  models/
    vision.py            266        model zoo, hierarchical evaluation, temperature scaling
    risk.py              271        disease-pressure index + alert construction
    registry.py          100        artefact persistence + model cards
  train/
    download_data.py      31        stage 0
    extract_features.py  251        stage 1 — features + audit
    train_vision.py      436        stage 2 — train, select, calibrate, explain
    train_risk.py        273        stage 3 — hazard layer + live alerts
  serve/api.py           313        FastAPI: triage, alerts, risk series, model card
  dashboard/
    build_dashboard.py   389        self-contained offline HTML dashboard
    app.py               196        Streamlit dashboard
  reports/build_report.py 449       PDF technical report
tests/                             32 unit tests (all passing) + 14 integration tests
```

**Total: 5,400 lines of Python.**

### 4.1 The 334 features (no CNN, no GPU, ~11 ms/image)

- **Colour histograms (176)** — H/S/V marginals (32/16/32) + R/G/B (32 each).
- **Spatial grid (96)** — per-cell mean & std of RGB over a 4×4 grid → lesion localisation.
- **Texture (45)** — gradient-magnitude histogram, Laplacian energy, Shannon entropy,
  rotation-invariant uniform LBP (10 bins).
- **Morphology (17)** — green/lesion/yellow/background coverage, connected-component lesion
  count and size, leaf silhouette geometry, circular hue statistics.

### 4.2 Three evaluation axes (because they answer three different questions)

| Axis | Question | Metric |
|---|---|---|
| 38-class | *which disease?* | accuracy, macro-F1, top-3 accuracy |
| 14-crop | *whose advice applies?* | crop accuracy, macro-F1 |
| binary | *diseased at all?* | accuracy, F1, AUC |

### 4.3 The hazard index (stage 3, written, not yet run)

```
risk_score = 100 / max_host_weight × host × season × temp_fit × humidity_fit × wetness_fit
```

- **host** — real share of diseased samples for that crop *and* the real within-crop share
  of that specific disease, both measured on the PlantVillage label distribution.
- **season** — phenological gate: is the crop inside its growing temperature band?
- **temp_fit / humidity_fit** — Gaussian/band responses around documented pathogen optima.
- **wetness_fit** — saturating response to the count of humid, pathogen-active days.

All 17 disease profiles carry explicit `pv_crop` + `pv_disease` keys so the host term
resolves to a real PlantVillage class (verified: 0 profiles with a zero prior).

---

## 5. Bugs found and fixed during the build (important for whoever resumes)

| # | Bug | Symptom | Fix |
|---|---|---|---|
| 1 | `externally-managed-environment` (PEP 668) + a dead Aliyun mirror in `PIP_INDEX_URL` | pip could not install anything | `--break-system-packages --index-url https://pypi.org/simple/` |
| 2 | LBP uniform-pattern lookup indexed the image, not the pattern table | `IndexError` on every image | pattern-level mapping array |
| 3 | Hamming distance **summed** across train rows instead of **min** | leakage detection never fired | `np.bitwise_count(xor).min(axis=1)` |
| 4 | Self-match not excluded in within-split duplicate detection | every row flagged as its own duplicate | diagonal set to 64 before `min` |
| 5 | `date_col` referenced out of scope in `risk.py` | `NameError` at scoring time | parameter threaded through `_score_pair` |
| 6 | Wetness threshold in **mm** but the feature was **wet-day count** | unit mismatch, meaningless index | renamed to `wetness_opt_days`, values re-derived |
| 7 | Risk score renormalised per frame | score not comparable across regions | fixed absolute scale (`max_host_weight`) |
| 8 | Open-Meteo: `soil_temperature_0cm_mean`, `soil_moisture_0_to_1cm`, `vapour_pressure_deficit` | HTTP 400 on every archive request | soil vars are hourly-only → dropped; VPD → `vapour_pressure_deficit_max` |
| 9 | `Powdery_mildew` profile had **no** PlantVillage label (Grape has no mildew class) | silent zero prior | profiles rebuilt: 17 crop/disease pairs, each with a real label |
| 10 | `predict_proba` columns not aligned to the canonical label space | silent class-index shift when a class is absent | `align_to_label_space()` |
| 11 | **OOM kill** at 3 GB during ExtraTrees | process killed mid-training | float32 features, `class_weight='balanced'` (not `_subsample`), 150 trees, `min_samples_leaf=2`, and **only the current leader kept resident** |
| 12 | `--force` deleted the shard feature cache | 15 min of extraction lost | `--force` no longer touches shard caches; caches keyed by a feature-parameter hash |

---

## 6. How to resume

### 6.1 Environment (the sandbox was reset once and lost packages)

```bash
cd /workspace/agri-disease-radar
unset PIP_INDEX_URL PIP_TRUSTED_HOST UV_INDEX_URL UV_DEFAULT_INDEX
python3 -m pip install --break-system-packages --index-url https://pypi.org/simple/ \
  -r requirements.txt
```

### 6.2 Check the in-flight run first

```bash
tail -20 artifacts/logs/train_vision.log     # is LightGBM done?
ls -la artifacts/models/ artifacts/vision_metrics.json
```

If the run was killed, restart it — the feature cache is intact, so it resumes from
`data/processed/pv_features.npz` in ~4–6 minutes:

```bash
PYTHONPATH=src python3 -m adr.train.train_vision
```

### 6.3 Then run the remaining stages in order

```bash
PYTHONPATH=src python3 -m adr.train.train_risk        # stage 3 — needs network
PYTHONPATH=src python3 -m adr.dashboard.build_dashboard # stage 4
PYTHONPATH=src python3 -m adr.reports.build_report     # stage 5
python3 -m pytest tests -q                            # integration tests now activate
PYTHONPATH=src python3 -m uvicorn adr.serve.api:app --port 8000
python3 scripts/smoke_test.py                         # 6 endpoint checks
```

### 6.4 Known risk in stage 3

`train_risk` has **never been executed**. Two things to watch:

1. `score_forecast` concatenates a 90-day archive tail with the forecast before computing
   rolling windows, so the 30-day features have history. If `tmean_30d` comes out all-NaN
   the forecast dates are outside the tail — check `data/interim/weather_cache/`.
2. The archive fetch is 14 regions × 11 years. It is cached on disk under
   `data/interim/weather_cache/`, so a re-run is free.

---

## 7. Explicitly unfinished / not built

- **Stages 3–6 have never run.** The hazard index, dashboard, PDF and API responses are
  code-complete but unproven against real data.
- **No dashboard/PDF artefacts exist yet** (`artifacts/reports/` and `artifacts/figures/`
  are empty).
- **No trained model artefact exists yet** (`artifacts/models/` is empty).
- **The hazard layer is not validated against outbreak incidence.** No field-incidence
  dataset was obtainable; the DengAI-style public mirrors probed were all dead. This is
  stated in the model card and the README, not hidden.
- **No deployment.** `website_deploy` requires explicit user confirmation; none was given,
  and the questionnaire was skipped. The dashboard is delivered as a self-contained local
  HTML file instead.
- **`make pipeline` has never been run as a single command** — each stage was run
  individually.

---

## 8. Honest caveats to carry into any conversation about this project

1. PlantVillage images are **laboratory/greenhouse captures on uniform backgrounds**.
   Accuracy on real field photographs will be lower than reported here.
2. The model predicts **symptom type**, not severity, prevalence or yield loss.
3. The **hazard index is not an incidence model.** It estimates how favourable conditions
   are for infection; it does not know whether a pathogen is present.
4. Host-susceptibility priors inherit **image-dataset sampling bias**, which is not field
   epidemiology.
5. Weather is resolved at **~10 km**; valley and canopy microclimate are not captured.
6. Outputs are **advisory only** and do not replace an agronomist's diagnosis.

---

## 9. Quick reference — commands

```bash
make setup          # install deps
make download       # stage 0
make features       # stage 1
make train-vision   # stage 2
make train-hazard   # stage 3
make dashboard      # stage 4
make report         # stage 5
make pipeline       # all of the above
make serve          # FastAPI on :8000, docs at /docs
make test           # pytest
make lint           # syntax gate
./scripts/package.sh # build the delivery zip
```

---

## 10. Data sources and licences

| Source | URL | Licence |
|---|---|---|
| PlantVillage (HF mirror `GVJahnavi/PlantVillage_dataset`) | https://huggingface.co/datasets/GVJahnavi/PlantVillage_dataset | CC BY-SA 4.0 |
| Open-Meteo historical weather API | https://open-meteo.com/en/docs/historical-weather-api | CC BY 4.0 |
| Open-Meteo forecast API | https://open-meteo.com/en/docs | CC BY 4.0 |

Both APIs are key-free. Every response is cached on disk and fingerprinted with SHA-256
in `artifacts/provenance/downloads.json`.
