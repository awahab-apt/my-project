"""Reading PlantVillage parquet shards into a workable in-memory form."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow.parquet as pq

from ..utils import get_logger
from .classes import CLASS_NAMES

log = get_logger("adr.data.images")


@dataclass
class SplitData:
    """Decoded split: raw image bytes, integer labels and per-row provenance."""
    bytes_: list[bytes]
    labels: np.ndarray
    paths: np.ndarray
    source: str

    def __len__(self) -> int:
        return len(self.bytes_)

    def label_names(self) -> list[str]:
        return [CLASS_NAMES[i] for i in self.labels]

    def subset(self, idx: np.ndarray) -> "SplitData":
        return SplitData(
            bytes_=[self.bytes_[i] for i in idx],
            labels=self.labels[idx],
            paths=self.paths[idx],
            source=self.source,
        )


def _image_column_bytes(value: Any) -> bytes:
    """HF `image` dtype stores a struct {bytes, path}; handle both forms."""
    if isinstance(value, dict):
        if value.get("bytes"):
            return value["bytes"]
        raise ValueError(f"Image struct has no bytes: {value}")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise TypeError(f"Unsupported image payload type: {type(value)}")


def iter_shard(path: str | Path, columns: list[str] | None = None) -> Iterator[tuple[bytes, int, str]]:
    """Yield (image_bytes, label, path) from one parquet shard, streaming."""
    pf = pq.ParquetFile(path)
    cols = columns or ["image", "label"]
    for batch in pf.iter_batches(batch_size=512, columns=cols):
        data = batch.to_pydict()
        images = data.get("image", [])
        labels = data.get("label", [])
        for i, img in enumerate(images):
            raw = _image_column_bytes(img)
            label = int(labels[i]) if labels else -1
            rel = ""
            if isinstance(img, dict):
                rel = str(img.get("path") or "")
            yield raw, label, rel


def load_split(shards: list[str | Path], source: str, limit: int | None = None) -> SplitData:
    """Load and concatenate one or more parquet shards into a SplitData."""
    all_bytes: list[bytes] = []
    all_labels: list[int] = []
    all_paths: list[str] = []
    for shard in shards:
        shard = Path(shard)
        log.info("Loading shard %s", shard.name)
        for raw, label, rel in iter_shard(shard):
            all_bytes.append(raw)
            all_labels.append(label)
            all_paths.append(f"{shard.stem}:{rel}")
            if limit and len(all_bytes) >= limit:
                break
        if limit and len(all_bytes) >= limit:
            break
    labels = np.asarray(all_labels, dtype=np.int16)
    log.info("%s split: %d images, %d classes present", source, len(all_bytes), len(np.unique(labels)))
    return SplitData(bytes_=all_bytes, labels=labels, paths=np.asarray(all_paths), source=source)


def class_counts(labels: np.ndarray) -> dict[str, int]:
    uniq, counts = np.unique(labels, return_counts=True)
    return {CLASS_NAMES[int(i)]: int(c) for i, c in zip(uniq, counts)}
