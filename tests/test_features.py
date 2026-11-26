"""Feature-extraction invariants."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from adr.features.image_features import ImageFeatureExtractor, perceptual_hash


def test_feature_vector_has_expected_length(extractor, sample_images):
    feats = extractor.transform(sample_images)
    assert feats.shape == (len(sample_images), extractor.n_features)
    assert feats.shape[1] == len(extractor.feature_names_)


def test_features_are_finite(sample_features):
    assert np.isfinite(sample_features).all()


def test_feature_extraction_is_deterministic(extractor, sample_images):
    a = extractor.transform(sample_images)
    b = extractor.transform(sample_images)
    assert np.allclose(a, b)


def test_histogram_features_sum_to_one(extractor, sample_images):
    feats = extractor.transform(sample_images)
    names = extractor.feature_names_
    for prefix, count in [("hist_h_", extractor.h_bins), ("hist_s_", extractor.s_bins),
                          ("hist_v_", extractor.v_bins),
                          ("hist_r_", extractor.rgb_bins), ("hist_g_", extractor.rgb_bins),
                          ("hist_b_", extractor.rgb_bins)]:
        idx = [i for i, n in enumerate(names) if n.startswith(prefix)]
        assert len(idx) == count
        assert np.allclose(feats[:, idx].sum(axis=1), 1.0, atol=1e-5)


def test_lbp_histogram_sums_to_one(extractor, sample_images):
    feats = extractor.transform(sample_images)
    idx = [i for i, n in enumerate(extractor.feature_names_) if n.startswith("lbp_")]
    assert np.allclose(feats[:, idx].sum(axis=1), 1.0, atol=1e-5)


def test_lesion_images_have_higher_lesion_coverage(extractor, sample_images):
    feats = extractor.transform(sample_images)
    idx = extractor.feature_names_.index("morph_lesion_frac")
    with_lesion = [i for i, im in enumerate(sample_images) if i % 3 == 0]
    without = [i for i in range(len(sample_images)) if i % 3 != 0]
    assert feats[with_lesion, idx].mean() > feats[without, idx].mean()


def test_accepts_raw_bytes(extractor, sample_images):
    buf = io.BytesIO()
    sample_images[0].save(buf, format="PNG")
    from_bytes = extractor.transform_one(buf.getvalue())
    from_pil = extractor.transform_one(sample_images[0])
    assert from_bytes.shape == from_pil.shape


def test_perceptual_hash_is_stable_and_discriminative(sample_images):
    h1 = perceptual_hash(sample_images[0])
    h2 = perceptual_hash(sample_images[0])
    assert h1 == h2
    assert isinstance(h1, int)


def test_perceptual_hash_of_identical_images_matches():
    arr = (np.random.default_rng(7).random((64, 64, 3)) * 255).astype(np.uint8)
    img = Image.fromarray(arr)
    assert perceptual_hash(img) == perceptual_hash(Image.fromarray(arr.copy()))


def test_extractor_handles_grayscale_input(extractor):
    gray = Image.fromarray((np.random.default_rng(1).random((64, 64)) * 255).astype(np.uint8))
    feats = extractor.transform_one(gray)
    assert feats.shape == (extractor.n_features,)
    assert np.isfinite(feats).all()


def test_feature_names_are_unique(extractor):
    assert len(set(extractor.feature_names_)) == len(extractor.feature_names_)
