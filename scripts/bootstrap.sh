#!/usr/bin/env bash
# One-command bootstrap: install dependencies, run the full pipeline, verify.
#
#   ./scripts/bootstrap.sh              # full pipeline
#   ./scripts/bootstrap.sh --smoke     # tiny slice, for CI
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:src"

SMOKE=0
[[ "${1:-}" == "--smoke" ]] && SMOKE=1

PY=${PYTHON:-python3}

echo "==> Installing dependencies"
$PY -m pip install --break-system-packages --upgrade pip >/dev/null 2>&1 || \
  $PY -m pip install --upgrade pip >/dev/null 2>&1 || true
$PY -m pip install --break-system-packages -r requirements.txt || \
  $PY -m pip install -r requirements.txt

echo "==> Stage 1/6  download"
if [[ $SMOKE -eq 1 ]]; then
  echo "   (smoke mode: using whatever raw data is present)"
else
  $PY -m adr.train.download_data
fi

echo "==> Stage 2/6  features + dataset audit"
if [[ $SMOKE -eq 1 ]]; then
  $PY -m adr.train.extract_features --limit 400 --force
else
  $PY -m adr.train.extract_features
fi

echo "==> Stage 3/6  train vision model"
if [[ $SMOKE -eq 1 ]]; then
  $PY -m adr.train.train_vision --limit 1500
else
  $PY -m adr.train.train_vision
fi

echo "==> Stage 4/6  climate hazard layer"
$PY -m adr.train.train_risk

echo "==> Stage 5/6  dashboard"
$PY -m adr.dashboard.build_dashboard

echo "==> Stage 6/6  technical report"
$PY -m adr.reports.build_report

echo "==> Tests"
$PY -m pytest tests -q

echo
echo "Done. Artefacts:"
ls -la artifacts/reports/ 2>/dev/null || true
echo
echo "Start the service with:  make serve"
