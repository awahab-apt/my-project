"""End-to-end smoke test against a running service.

    uvicorn adr.serve.api:app --port 8000 &
    python scripts/smoke_test.py

Exercises every endpoint with real requests and exits non-zero on failure.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"


def get(path: str) -> tuple[int, object]:
    try:
        with urllib.request.urlopen(f"{BASE}{path}", timeout=20) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()[:200]


def post_image(path: str, seed: int = 3) -> tuple[int, object]:
    rng = np.random.default_rng(seed)
    arr = np.full((96, 96, 3), 214, dtype=np.uint8)
    yy, xx = np.mgrid[0:96, 0:96]
    mask = (xx - 48) ** 2 + (yy - 48) ** 2 < 30 ** 2
    arr[mask] = np.stack([rng.integers(70, 110, mask.sum()),
                          rng.integers(120, 165, mask.sum()),
                          rng.integers(35, 70, mask.sum())], axis=1).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    boundary = "----smoketest"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="leaf.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + buf.getvalue() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{BASE}{path}", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=40) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()[:200]


def main() -> int:
    failures: list[str] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    status, body = get("/health")
    check("GET /health", status == 200 and body.get("status") == "ok", body)

    status, body = get("/model/card")
    check("GET /model/card", status == 200 and bool(body.get("limitations")), status)

    status, body = post_image("/predict")
    ok = status == 200 and isinstance(body, dict) and "top_crop" in body
    check("POST /predict", ok, body.get("top_crop") if isinstance(body, dict) else body)

    status, body = get("/alerts?limit=5")
    check("GET /alerts", status == 200 and isinstance(body, list), f"{len(body) if isinstance(body, list) else body} rows")

    status, body = get("/regions")
    check("GET /regions", status == 200 and len(body) >= 10, status)

    status, body = get("/metrics/predictions")
    check("GET /metrics/predictions", status == 200, status)

    if failures:
        print(f"\n{len(failures)} check(s) failed: {failures}")
        return 1
    print("\nAll smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
