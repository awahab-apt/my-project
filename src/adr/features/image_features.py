"""Hand-crafted image features for leaf-disease classification.

The platform deliberately does not require a GPU or a deep-learning runtime:
every feature here is computable on CPU in milliseconds and each one encodes a
specific, auditable visual signal. That keeps the whole pipeline reproducible
on a laptop and makes each prediction explainable.

Feature groups
--------------
colour_hist   : H/S/V and R/G/B marginal histograms (pigment signature)
spatial       : per-cell mean/std RGB over a grid (lesion localisation)
texture       : gradient magnitude histogram, Laplacian energy, LBP, entropy
morphology    : leaf coverage, lesion coverage/size/count, silhouette geometry
"""
from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

try:  # scipy is a hard requirement but degrade gracefully for unit tests
    from scipy import fft as _fft
    from scipy import ndimage as _ndimage
    _HAVE_SCIPY = True
except Exception:  # pragma: no cover
    _HAVE_SCIPY = False


def _lbp_uniform_hist(gray: np.ndarray, nbins: int = 10) -> np.ndarray:
    """Rotation-invariant uniform Local Binary Pattern histogram."""
    padded = np.pad(gray, 1, mode="edge")
    center = padded[1:-1, 1:-1]
    neigh = [
        padded[0:-2, 1:-1], padded[0:-2, 2:], padded[1:-1, 2:],
        padded[2:, 2:], padded[2:, 1:-1], padded[2:, 0:-2],
        padded[1:-1, 0:-2], padded[0:-2, 0:-2],
    ]
    code = np.zeros_like(center, dtype=np.uint8)
    for i, nb in enumerate(neigh):
        code |= ((nb >= center).astype(np.uint8) << i)
    # Uniform patterns: runs of 0s and 1s of equal length.
    bits = np.array([[int(x) for x in f"{i:08b}"] for i in range(256)], dtype=np.uint8)
    trans = bits ^ np.roll(bits, 1, axis=1)
    uniform = (trans.sum(axis=1) <= 2)
    mapping = np.full(256, nbins - 1, dtype=np.int64)
    mapping[uniform] = np.minimum(
        np.rint(bits[uniform].sum(axis=1) / 8.0), nbins - 1
    ).astype(np.int64)
    hist = np.bincount(mapping[code.ravel()], minlength=nbins).astype(np.float64)
    total = hist.sum()
    return hist / total if total else hist


def perceptual_hash(img: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """64-bit DCT perceptual hash used for near-duplicate leakage detection."""
    size = hash_size * highfreq_factor
    small = img.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float64)
    if _HAVE_SCIPY:
        dct = _fft.dctn(arr, type=2, norm="ortho")
    else:  # pragma: no cover - fallback FFT implementation
        tmp = np.fft.fft2(arr)
        dct = np.real(np.fft.ifft2(tmp * np.fft.fft2(np.eye(size))))
    low = dct[:hash_size, :hash_size].flatten()
    med = np.median(low[1:])
    bits = (low > med).astype(np.uint64)
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


class ImageFeatureExtractor:
    """sklearn-style transformer: images (PIL or raw bytes) -> float32 vector."""

    def __init__(
        self,
        image_size: int = 128,
        h_bins: int = 32,
        s_bins: int = 16,
        v_bins: int = 32,
        rgb_bins: int = 32,
        spatial_grid: int = 4,
        texture_bins: int = 32,
        lbp_bins: int = 10,
    ) -> None:
        self.image_size = image_size
        self.h_bins, self.s_bins, self.v_bins = h_bins, s_bins, v_bins
        self.rgb_bins = rgb_bins
        self.spatial_grid = spatial_grid
        self.texture_bins = texture_bins
        self.lbp_bins = lbp_bins
        self.feature_names_: list[str] = self._build_names()

    # ------------------------------------------------------------------ names
    def _build_names(self) -> list[str]:
        names: list[str] = []
        names += [f"hist_h_{i}" for i in range(self.h_bins)]
        names += [f"hist_s_{i}" for i in range(self.s_bins)]
        names += [f"hist_v_{i}" for i in range(self.v_bins)]
        for ch in "rgb":
            names += [f"hist_{ch}_{i}" for i in range(self.rgb_bins)]
        g = self.spatial_grid
        for r in range(g):
            for c in range(g):
                for stat in ("mean", "std"):
                    for ch in "rgb":
                        names.append(f"grid_{r}{c}_{stat}_{ch}")
        names += [f"grad_hist_{i}" for i in range(self.texture_bins)]
        names += ["laplacian_energy", "gray_entropy", "gradient_mean"]
        names += [f"lbp_{i}" for i in range(self.lbp_bins)]
        names += [
            "morph_green_frac", "morph_lesion_frac", "morph_yellow_frac",
            "morph_background_frac", "morph_leaf_frac", "morph_lesion_count",
            "morph_largest_lesion_frac", "morph_bbox_aspect", "morph_bbox_fill",
            "morph_centroid_x", "morph_centroid_y", "morph_hue_circular_mean",
            "morph_hue_circular_resultant", "morph_mean_saturation", "morph_mean_value",
            "morph_color_diversity", "morph_contrast",
        ]
        return names

    @property
    def n_features(self) -> int:
        return len(self.feature_names_)

    # ------------------------------------------------------------- conversion
    def _to_rgb_array(self, image: Image.Image | np.ndarray | bytes) -> np.ndarray:
        if isinstance(image, bytes):
            image = Image.open(io.BytesIO(image))
        if isinstance(image, np.ndarray):
            arr = image
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            return arr
        return np.asarray(
            image.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

    # --------------------------------------------------------------- features
    def transform_one(self, image: Image.Image | np.ndarray | bytes) -> np.ndarray:
        arr = self._to_rgb_array(image)
        if arr.shape[0] != self.image_size or arr.shape[1] != self.image_size:
            pil = Image.fromarray(arr).resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            arr = np.asarray(pil, dtype=np.uint8)

        feats: list[float] = []

        # ---- HSV (OpenCV-style scaling: H in [0,180), S/V in [0,255])
        rgb = arr.astype(np.float32) / 255.0
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        maxc = rgb.max(axis=-1)
        minc = rgb.min(axis=-1)
        delta = maxc - minc
        hue = np.zeros_like(maxc)
        mask = delta > 1e-6
        idx = mask & (maxc == r)
        hue[idx] = (60 * ((g[idx] - b[idx]) / delta[idx]) + 360) % 360
        idx = mask & (maxc == g)
        hue[idx] = (60 * ((b[idx] - r[idx]) / delta[idx]) + 120) % 360
        idx = mask & (maxc == b)
        hue[idx] = (60 * ((r[idx] - g[idx]) / delta[idx]) + 240) % 360
        sat = np.where(maxc > 1e-6, delta / np.maximum(maxc, 1e-6), 0.0)
        val = maxc

        h8 = (hue / 360.0 * self.h_bins).astype(np.int32).clip(0, self.h_bins - 1)
        s8 = (sat * self.s_bins).astype(np.int32).clip(0, self.s_bins - 1)
        v8 = (val * self.v_bins).astype(np.int32).clip(0, self.v_bins - 1)
        feats.extend(np.bincount(h8.ravel(), minlength=self.h_bins) / h8.size)
        feats.extend(np.bincount(s8.ravel(), minlength=self.s_bins) / s8.size)
        feats.extend(np.bincount(v8.ravel(), minlength=self.v_bins) / v8.size)

        for ch in range(3):
            q = np.clip((rgb[..., ch] * self.rgb_bins).astype(np.int32), 0, self.rgb_bins - 1)
            feats.extend(np.bincount(q.ravel(), minlength=self.rgb_bins) / q.size)

        # ---- spatial grid statistics
        g = self.spatial_grid
        h, w = rgb.shape[:2]
        ys = np.linspace(0, h, g + 1).astype(int)
        xs = np.linspace(0, w, g + 1).astype(int)
        for r_i in range(g):
            for c_i in range(g):
                cell = rgb[ys[r_i]:ys[r_i + 1], xs[c_i]:xs[c_i + 1]]
                if cell.size == 0:
                    cell = rgb
                feats.extend(cell.reshape(-1, 3).mean(axis=0).tolist())
                feats.extend(cell.reshape(-1, 3).std(axis=0).tolist())

        # ---- texture
        gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
        gy = np.abs(np.diff(gray, axis=0))
        gx = np.abs(np.diff(gray, axis=1))
        grad = np.zeros_like(gray)
        grad[:-1, :] += gy
        grad[:, :-1] += gx
        grad /= 2.0
        gq = np.clip((grad / (grad.max() + 1e-6) * self.texture_bins).astype(np.int32), 0, self.texture_bins - 1)
        feats.extend(np.bincount(gq.ravel(), minlength=self.texture_bins) / gq.size)
        if _HAVE_SCIPY:
            lap = _ndimage.laplace(gray)
        else:  # pragma: no cover
            lap = np.gradient(np.gradient(gray, axis=0), axis=1)
        feats.append(float(np.var(lap)))
        hist_vals, _ = np.histogram(gray.ravel(), bins=32, range=(0, 1), density=True)
        probs = hist_vals / (hist_vals.sum() + 1e-12)
        feats.append(float(-np.sum(probs * np.log2(probs + 1e-12))))
        feats.append(float(grad.mean()))

        gray_small = Image.fromarray((gray * 255).astype(np.uint8)).resize((64, 64), Image.Resampling.BILINEAR)
        gray_np = np.asarray(gray_small, dtype=np.float32) / 255.0
        feats.extend(_lbp_uniform_hist(gray_np, self.lbp_bins).tolist())

        # ---- morphology / lesion geometry
        hue_deg = hue
        green = (hue_deg >= 35) & (hue_deg <= 95) & (sat > 0.25) & (val > 0.15)
        brown = (((hue_deg >= 5) & (hue_deg <= 35)) | (hue_deg > 340)) & (val < 0.65)
        yellow = (hue_deg >= 40) & (hue_deg <= 65) & (sat > 0.45) & (val > 0.55)
        background = (val > 0.85) & (sat < 0.12)
        leaf = ~background
        feats.append(float(green.mean()))
        lesion_mask = brown | yellow
        feats.append(float(lesion_mask.mean()))
        feats.append(float(yellow.mean()))
        feats.append(float(background.mean()))
        feats.append(float(leaf.mean()))
        if _HAVE_SCIPY:
            lbl, n = _ndimage.label(lesion_mask)
            if n > 0:
                sizes = np.bincount(lbl.ravel())[1:]
                feats.append(float(np.log1p(n) / 5.0))
                feats.append(float(sizes.max() / lesion_mask.size))
            else:
                feats.append(0.0)
                feats.append(0.0)
        else:  # pragma: no cover
            feats.extend([0.0, 0.0])

        ys_idx, xs_idx = np.nonzero(leaf)
        if ys_idx.size > 20:
            y0, y1 = ys_idx.min(), ys_idx.max() + 1
            x0, x1 = xs_idx.min(), xs_idx.max() + 1
            bbox_area = (y1 - y0) * (x1 - x0)
            feats.append(float((x1 - x0) / max(1, (y1 - y0))))
            feats.append(float(leaf.sum() / max(1, bbox_area)))
            feats.append(float((ys_idx.mean() / h) - 0.5))
            feats.append(float((xs_idx.mean() / w) - 0.5))
        else:
            feats.extend([1.0, 0.0, 0.0, 0.0])

        ang = np.deg2rad(hue_deg * 2.0)  # doubled angle for circular mean
        c_mean = np.cos(ang).mean()
        s_mean = np.sin(ang).mean()
        feats.append(float(np.arctan2(s_mean, c_mean) / 2.0))
        feats.append(float(np.hypot(c_mean, s_mean)))
        feats.append(float(sat.mean()))
        feats.append(float(val.mean()))
        cell_colors = rgb.reshape(-1, 3)
        feats.append(float(np.mean(np.std(cell_colors, axis=0))))
        feats.append(float(np.std(val)))

        out = np.asarray(feats, dtype=np.float32)
        if out.size != self.n_features:  # pragma: no cover - defensive
            raise RuntimeError(f"feature length {out.size} != expected {self.n_features}")
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def transform(self, images: list[Any], n_jobs: int = 1) -> np.ndarray:
        if n_jobs <= 1:
            rows = [self.transform_one(im) for im in images]
        else:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                rows = list(pool.map(_extract_worker, [(images[i], self._params()) for i in range(len(images))], chunksize=64))
        return np.vstack(rows)

    def fit(self, images: list[Any] | None = None, y: Any = None) -> "ImageFeatureExtractor":
        return self

    def fit_transform(self, images: list[Any], y: Any = None, n_jobs: int = 1) -> np.ndarray:
        return self.transform(images, n_jobs=n_jobs)

    def _params(self) -> dict[str, Any]:
        return {
            "image_size": self.image_size, "h_bins": self.h_bins, "s_bins": self.s_bins,
            "v_bins": self.v_bins, "rgb_bins": self.rgb_bins, "spatial_grid": self.spatial_grid,
            "texture_bins": self.texture_bins, "lbp_bins": self.lbp_bins,
        }


_WORKER_EXTRACTOR: ImageFeatureExtractor | None = None


def _init_worker(params: dict[str, Any]) -> None:
    global _WORKER_EXTRACTOR
    _WORKER_EXTRACTOR = ImageFeatureExtractor(**params)


def _extract_worker(payload: tuple[Any, dict[str, Any]]) -> np.ndarray:
    image, params = payload
    global _WORKER_EXTRACTOR
    if _WORKER_EXTRACTOR is None:
        _WORKER_EXTRACTOR = ImageFeatureExtractor(**params)
    return _WORKER_EXTRACTOR.transform_one(image)
