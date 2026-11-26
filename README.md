# Agri Outbreak Radar

A reproducible MLOps platform for **crop-disease triage** and **climate-driven scouting
prioritisation**, built around two real public datasets and no hand-waved numbers.

| Module | Question it answers | Data |
|---|---|---|
| **Vision triage** | *What disease is this leaf showing?* | PlantVillage — 54,381 images, 38 classes, 14 crops |
| **Climate hazard** | *Where should the scouting team look first?* | Open-Meteo ERA5 archive + live 14-day forecast, 14 agro-regions |

Everything in this repository runs end-to-end on a laptop CPU in about 25 minutes, with no GPU
and no API keys.

---

## What makes this more than a notebook

- **Provenance you can audit.** Every byte downloaded is fingerprinted with SHA-256 and written
  to a provenance manifest that is stored next to the model card.
- **A leakage audit, not a leak.** PlantVillage contains repeated captures of the same leaf.
  A naive split puts near-duplicates of training images into the test set. Every image gets a
  64-bit DCT perceptual hash; test rows matching a training row are detected and the headline
  numbers are re-scored without them.
- **Calibration as a first-class concern.** Gradient-boosted ensembles are over-confident, and
  an over-confident triage tool is worse than an uncertain one in the field. A single
  temperature parameter is fitted on the validation split.
- **Three evaluation axes.** 38-class (which disease), 14-crop (whose advice applies), and
  binary (diseased or not) — because those are three different questions.
- **Explainable features.** No CNN, no GPU: every feature is a visible property of the leaf
  (lesion coverage, pigment distribution, texture energy), which is what makes SHAP output
  arguable rather than merely decorative.
- **Honest scope.** The hazard layer is an agronomic prior over real weather and is *not*
  validated against outbreak incidence — no field-incidence dataset exists in this build. The
  model card says so, and the API refuses to return a severity or loss estimate.

---

## Quick start

```bash
make setup      # install dependencies
make pipeline   # download → features → train → hazard → dashboard → report
make serve      # FastAPI on http://localhost:8000 (docs at /docs)
make test       # pytest suite
```

`make pipeline` writes:

| Artefact | What it is |
|---|---|
| `artifacts/reports/dashboard.html` | Self-contained interactive dashboard (offline, no CDN) |
| `artifacts/reports/technical_report.pdf` | Technical report with every real figure |
| `artifacts/models/vision_model.joblib` | Trained model + model card |
| `artifacts/quality/*.json` | Data-quality gate verdicts |
| `data/processed/radar.sqlite` | Unified store: climate, risk, alerts, predictions |
| `artifacts/run_log.jsonl` | Append-only execution log with seeds and git SHA |

---

## Layout

```
src/adr/
  config.py              single source of truth: paths, seeds, hyper-parameters, regions
  utils.py               logging, determinism, JSON IO, run tracking
  data/
    sources.py           downloads + SHA-256 provenance manifest
    images.py            parquet ingestion for PlantVillage
    classes.py           the 38-class label space and its crop/disease hierarchy
    weather.py           Open-Meteo client + agronomic feature engineering
    quality.py           data-quality gates (hard-fail, never silent)
    store.py             SQLite persistence layer
  features/
    image_features.py    334 interpretable image features + perceptual hash
  models/
    vision.py            model zoo, hierarchical evaluation, temperature scaling
    risk.py              disease-pressure index and alert construction
    registry.py          artefact persistence and model cards
  train/
    extract_features.py  stage 1 — features + dataset audit
    train_vision.py      stage 2 — train, select, calibrate, explain
    train_risk.py        stage 3 — climate hazard layer + live alerts
  serve/api.py           FastAPI service
  dashboard/             HTML dashboard builder + Streamlit app
  reports/               PDF report generator
tests/                   pytest suite over every layer
```

---

## Pipeline stages

| Stage | Command | Runtime (2 vCPU) | Output |
|---|---|---|---|
| 1 · Download | `make download` | ~6 min | `data/raw/*.parquet`, provenance manifest |
| 2 · Features + audit | `make features` | ~13 min | `pv_features.npz`, quality report |
| 3 · Train vision | `make train-vision` | ~6 min | model + metrics + SHAP |
| 4 · Hazard layer | `make train-hazard` | ~3 min | SQLite store, archive + forecast alerts |
| 5 · Dashboard | `make dashboard` | ~10 s | `dashboard.html` |
| 6 · Report | `make report` | ~30 s | `technical_report.pdf` |

---

## API

```bash
curl -X POST http://localhost:8000/predict -F "file=@leaf.jpg"
curl "http://localhost:8000/alerts?region=Lahore&limit=10"
curl "http://localhost:8000/risk/series?region=Lahore&crop=Wheat"
curl http://localhost:8000/model/card
```

Interactive documentation: <http://localhost:8000/docs>

---

## Configuration

All tunables live in `config/config.yaml` and `src/adr/config.py`. The seed, the image size,
the leakage threshold, the alert threshold and the agro-region list are all in one place, and
every run records the seed and the git SHA it used.

---

## Data sources

| Source | URL | Licence |
|---|---|---|
| PlantVillage (Hugging Face mirror `GVJahnavi/PlantVillage_dataset`) | <https://huggingface.co/datasets/GVJahnavi/PlantVillage_dataset> | CC BY-SA 4.0 |
| Open-Meteo historical weather API | <https://open-meteo.com/en/docs/historical-weather-api> | CC BY 4.0 |
| Open-Meteo forecast API | <https://open-meteo.com/en/docs> | CC BY 4.0 |

Both APIs are key-free. The platform caches every response so a re-run never depends on the
network being up, and the cache key includes the location and date range.

---

## Limitations

Read these before using anything the platform outputs.

1. PlantVillage images are laboratory and greenhouse captures on largely uniform backgrounds.
   Accuracy on real field photographs — clutter, shadows, overlapping foliage — will be lower
   than the numbers reported here.
2. The model predicts *symptom type*, not severity, prevalence or yield loss.
3. The climate hazard index estimates how favourable conditions are for infection. It does not
   know whether a pathogen is present, and it is not validated against observed incidence.
4. Host-susceptibility priors inherit the sampling bias of an image dataset, which is not
   field epidemiology.
5. Weather is resolved at roughly 10 km; valley effects and canopy microclimate are not resolved.
6. Outputs are advisory. They do not replace an agronomist's diagnosis.

---

## License

MIT for the code. The datasets retain their own licences (see above).
