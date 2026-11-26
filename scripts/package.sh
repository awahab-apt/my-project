#!/usr/bin/env bash
# Package the repository for delivery.
#
#   ./scripts/package.sh [output.zip]
#
# Excludes the raw and processed datasets (they are re-fetched by `make download`)
# and the extracted feature cache, but keeps every metric, figure, model card,
# model artefact, the dashboard and the report.
set -euo pipefail

cd "$(dirname "$0")/.."
OUT="${1:-../agri-disease-radar.zip}"

rm -f "$OUT"

zip -r -q "$OUT" . \
  -x "data/raw/*" \
  -x "data/interim/*" \
  -x "data/processed/pv_features.npz" \
  -x "data/processed/shards/*" \
  -x "data/processed/climate_features.parquet" \
  -x "data/processed/risk_archive.csv.gz" \
  -x "data/processed/*.npy" \
  -x "**/__pycache__/*" \
  -x "*.pyc" \
  -x ".pytest_cache/*" \
  -x ".git/*" \
  -x "artifacts/logs/*.log"

echo "Packaged: $OUT ($(du -h "$OUT" | cut -f1))"
unzip -l "$OUT" | tail -5
