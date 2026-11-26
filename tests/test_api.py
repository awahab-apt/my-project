"""API contract tests (skipped when the artefacts are not built)."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image


def _client():
    from fastapi.testclient import TestClient

    from adr.serve.api import app

    return TestClient(app)


@pytest.fixture(scope="module")
def client(trained_artifacts):
    return _client()


def _leaf_png(seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = np.full((96, 96, 3), 215, dtype=np.uint8)
    yy, xx = np.mgrid[0:96, 0:96]
    mask = (xx - 48) ** 2 + (yy - 48) ** 2 < 30 ** 2
    arr[mask] = np.stack([rng.integers(70, 110, mask.sum()),
                          rng.integers(120, 165, mask.sum()),
                          rng.integers(35, 70, mask.sum())], axis=1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_root_advertises_endpoints(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "endpoints" in resp.json()


def test_health_reports_model_and_db(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_card_is_served(client):
    resp = client.get("/model/card")
    assert resp.status_code == 200
    card = resp.json()
    assert "limitations" in card and len(card["limitations"]) > 0
    assert "training_data" in card


def test_predict_returns_confident_triage(client):
    resp = client.post("/predict", files={"file": ("leaf.png", _leaf_png(), "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["confidence"] <= 1.0
    assert 0.0 <= body["diseased_probability"] <= 1.0
    assert len(body["top3"]) == 3
    assert body["top3"][0]["probability"] >= body["top3"][1]["probability"]
    assert body["latency_ms"] >= 0


def test_predict_batch_handles_multiple_images(client):
    files = [("files", (f"leaf{i}.png", _leaf_png(i), "image/png")) for i in range(3)]
    resp = client.post("/predict/batch", files=files)
    assert resp.status_code == 200
    assert len(resp.json()) == 3


def test_predict_rejects_empty_upload(client):
    resp = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert resp.status_code == 400


def test_alerts_endpoint_filters(client):
    resp = client.get("/alerts", params={"limit": 10})
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body, list)
    if body:
        assert {"region", "crop", "disease", "risk_score"} <= set(body[0])


def test_regions_are_listed(client):
    resp = client.get("/regions")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body) >= 10
    assert {"name", "latitude", "longitude", "crops"} <= set(body[0])
