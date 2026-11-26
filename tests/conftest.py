"""Shared pytest fixtures.

Unit tests must run in seconds on a laptop with no artefacts present, so the
suite synthesises its own data. Integration-style checks that need the trained
artefacts skip themselves when those artefacts are absent.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from adr.config import load_config  # noqa: E402
from adr.features.image_features import ImageFeatureExtractor  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


def _make_image(seed: int, size: int = 96, lesion: bool = False) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.full((size, size, 3), 220, dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    circle = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 < (size * 0.38) ** 2
    arr[circle] = np.stack([rng.integers(60, 120, circle.sum()),
                            rng.integers(120, 170, circle.sum()),
                            rng.integers(30, 70, circle.sum())], axis=1).astype(np.uint8)
    if lesion:
        ly, lx = size // 2, size // 2
        patch = arr[ly - 10:ly + 10, lx - 14:lx + 14]
        patch[..., 0] = rng.integers(80, 130, patch.shape[:2])
        patch[..., 1] = rng.integers(40, 80, patch.shape[:2])
        patch[..., 2] = rng.integers(20, 50, patch.shape[:2])
        arr[ly - 10:ly + 10, lx - 14:lx + 14] = patch
    return Image.fromarray(arr)


@pytest.fixture(scope="session")
def sample_images() -> list[Image.Image]:
    return [_make_image(i, lesion=(i % 3 == 0)) for i in range(8)]


@pytest.fixture(scope="session")
def extractor() -> ImageFeatureExtractor:
    return ImageFeatureExtractor(image_size=64)


@pytest.fixture(scope="session")
def sample_features(extractor, sample_images) -> np.ndarray:
    return extractor.transform(sample_images)


@pytest.fixture(scope="session")
def trained_artifacts(cfg):
    """Skip marker when the trained artefacts are not present."""
    model = cfg.paths.models / "vision_model.joblib"
    if not model.exists():
        pytest.skip("trained artefacts absent — run `make pipeline` first")
    return cfg
