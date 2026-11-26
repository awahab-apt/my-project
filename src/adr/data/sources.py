"""Dataset acquisition with caching and provenance tracking.

Two real, citable public sources are used:
  * PlantVillage (leaf images, 38 crop-disease classes) mirrored on the Hugging
    Face Hub as `GVJahnavi/PlantVillage_dataset`.
  * Open-Meteo historical + forecast weather APIs (no API key required).

Every download records its URL, SHA-256 checksum and timestamp in a provenance
manifest so results can be re-verified later.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from ..utils import get_logger, human_bytes, sha256_file, write_json

log = get_logger("adr.data.sources")

HF_DATASET = "GVJahnavi/PlantVillage_dataset"
HF_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/data"
PV_FILES = {
    "train_0": ("train-00000-of-00002.parquet", "pv_train_0.parquet"),
    "train_1": ("train-00001-of-00002.parquet", "pv_train_1.parquet"),
    "test": ("test-00000-of-00001.parquet", "pv_test.parquet"),
}
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"


@dataclass
class DownloadResult:
    name: str
    url: str
    path: Path
    bytes: int
    sha256: str
    cached: bool
    elapsed_s: float


class Provenance:
    """Append-only manifest of everything the pipeline pulled off the network."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.entries: list[dict[str, Any]] = []
        if self.path.exists():
            try:
                self.entries = json.loads(self.path.read_text()).get("downloads", [])
            except Exception:
                self.entries = []

    def record(self, result: DownloadResult, **extra: Any) -> None:
        entry = {
            "name": result.name,
            "url": result.url,
            "local_path": str(result.path),
            "bytes": result.bytes,
            "sha256": result.sha256,
            "cached": result.cached,
            "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **extra,
        }
        self.entries = [e for e in self.entries if e.get("name") != result.name]
        self.entries.append(entry)
        write_json(self.path, {"downloads": self.entries})

    def summary(self) -> dict[str, Any]:
        return {
            "n_downloads": len(self.entries),
            "total_bytes": sum(e.get("bytes", 0) for e in self.entries),
            "sources": sorted({e.get("url", "").split("/")[2] for e in self.entries if e.get("url")}),
        }


def download_file(url: str, dest: Path, name: str, timeout: int = 900, min_bytes: int = 1024) -> DownloadResult:
    """Stream a URL to disk with retries; skip the network when already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    cached = dest.exists() and dest.stat().st_size >= min_bytes
    if not cached:
        log.info("Downloading %s -> %s", name, dest)
        last_err: Exception | None = None
        for attempt in range(1, 6):
            try:
                with requests.get(url, stream=True, timeout=(30, timeout)) as resp:
                    resp.raise_for_status()
                    tmp = dest.with_suffix(dest.suffix + ".part")
                    with open(tmp, "wb") as fh:
                        for block in resp.iter_content(chunk_size=1 << 20):
                            if block:
                                fh.write(block)
                    tmp.replace(dest)
                break
            except Exception as exc:  # noqa: BLE001 - retry on any transport error
                last_err = exc
                wait = 3 * attempt
                log.warning("Attempt %s for %s failed (%s); retrying in %ss", attempt, name, exc, wait)
                time.sleep(wait)
        else:
            raise RuntimeError(f"Failed to download {name} from {url}: {last_err}")
    elapsed = time.perf_counter() - start
    size = dest.stat().st_size
    log.info("%s ready (%.1f MB, %s)", name, size / 1e6, human_bytes(size))
    return DownloadResult(
        name=name,
        url=url,
        path=dest,
        bytes=size,
        sha256=sha256_file(dest),
        cached=cached,
        elapsed_s=elapsed,
    )


def fetch_plantvillage(raw_dir: str | Path, provenance: Provenance) -> dict[str, Path]:
    """Ensure all three PlantVillage parquet shards are present locally."""
    raw = Path(raw_dir)
    out: dict[str, Path] = {}
    for key, (remote, local) in PV_FILES.items():
        url = f"{HF_BASE}/{remote}"
        dest = raw / local
        res = download_file(url, dest, key)
        provenance.record(res, dataset=HF_DATASET, kind="image-dataset", license="CC BY-SA 4.0 (PlantVillage)")
        out[key] = dest
    return out


def fetch_json(url: str, params: dict[str, Any], timeout: int = 60, retries: int = 4) -> dict[str, Any]:
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last = exc
            log.warning("Open-Meteo request failed (%s); retry %s/%s", exc, attempt, retries)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Open-Meteo request failed after {retries} attempts: {last}")



import time as _time
_orig_fetch_json = fetch_json
def fetch_json(url, params, retries=1, *args, **kwargs):
    for attempt in range(5):
        try:
            _time.sleep(15)
            return _orig_fetch_json(url, params, retries=1, *args, **kwargs)
        except RuntimeError as e:
            if "429" in str(e) and attempt < 4:
                print(f"429 rate-limit; sleeping 65s (attempt {attempt+1}/5)...")
                _time.sleep(65)
            else:
                raise
