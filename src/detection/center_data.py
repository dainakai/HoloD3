"""Training crops for the single-channel particle detector."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SIDE = 1024
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES and p.is_file())


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
    if image is None or image.shape != (SIDE, SIDE) or image.dtype != np.uint8:
        raise ValueError(f"Expected a {SIDE} x {SIDE} 8-bit image at {path}")
    return image


def _normalized_labels(path: Path, *, precise: bool = False) -> np.ndarray:
    dtype = np.float64 if precise else np.float32
    text = path.read_text().strip()
    if not text:
        return np.empty((0, 4), dtype=dtype)
    rows = np.loadtxt(io.StringIO(text), ndmin=2)
    if rows.shape[1] != 5 or np.any(rows[:, 0] != 0):
        raise ValueError(f"Expected class 0 followed by normalized x, y, width and height in {path}")
    return (rows[:, 1:] * SIDE).astype(dtype, copy=False)


def _simulated_frames(folder: Path):
    # The simulator records subpixel particle centers as well as rounded box edges.
    images = _images(folder / "minip")
    table = pd.read_csv(folder / "labels/xy_rois.csv", usecols=["file", "x_px", "y_px", "bbox_w", "bbox_h"])
    if not images or not table["file"].isin({p.name for p in images}).all():
        raise ValueError(f"Missing MinIP images in {folder}")
    by_file = {
        name: rows[["x_px", "y_px", "bbox_w", "bbox_h"]].to_numpy(dtype=np.float32)
        for name, rows in table.groupby("file")
    }
    for path in images:
        yield path, by_file.get(path.name, np.empty((0, 4), dtype=np.float32))


def load_training_frames(data: Path, synthetic: list[Path], *, precise_experimental: bool = False):
    """Read labeled training images once and fingerprint the ordered grayscale images and boxes."""
    sources = [[], [], []]
    validation = data / "validation/images"
    val_hashes = (
        {hashlib.sha256(_read_image(p)).digest() for p in _images(validation)} if validation.exists() else set()
    )
    seen = set()
    digest = hashlib.sha256()

    def add(group: int, path: Path, boxes: np.ndarray) -> None:
        xy, wh = boxes[:, :2], boxes[:, 2:]
        if not np.isfinite(boxes).all() or (xy < 0).any() or (xy >= SIDE).any() or (wh <= 0).any() or (wh > SIDE).any():
            raise ValueError(f"Invalid particle coordinates or sizes for {path}")
        image = _read_image(path)
        if image.min() == image.max():
            if len(boxes):
                raise ValueError(f"Constant image with particle annotations at {path}")
            return
        key = hashlib.sha256(image).digest()
        if key in val_hashes:
            raise ValueError(f"Training image also present in validation at {path}")
        if key in seen:
            return
        seen.add(key)
        sources[group].append((image, boxes))
        digest.update(bytes([group]) + key + hashlib.sha256(boxes.tobytes()).digest())

    images = _images(data / "train/images")
    if not images:
        raise ValueError(f"No training images in {data}")
    for path in images:
        label = data / "train/labels" / (path.stem + ".txt")
        simulated = path.name.startswith("synthetic_")
        add(int(simulated), path, _normalized_labels(label, precise=precise_experimental and not simulated))
    for folder in synthetic:
        for path, boxes in _simulated_frames(folder):
            add(2, path, boxes)
    if not any(len(boxes) for group in sources for _, boxes in group):
        raise ValueError("No labeled particles in the training set.")
    return sources, digest.hexdigest()


def _faint_weights(image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Find small particles with a weak but discernible signal in a simulated MinIP."""
    result = np.zeros(len(boxes), dtype=np.float32)
    indices = np.flatnonzero(boxes[:, 2:4].mean(axis=1) <= 7.5)
    if not len(indices):
        return result
    centers = np.rint(boxes[indices, :2]).astype(int)
    radius = np.arange(-10, 11)
    x = (centers[:, 0, None] + radius).clip(0, image.shape[1] - 1)
    y = (centers[:, 1, None] + radius).clip(0, image.shape[0] - 1)
    patch = image[y[:, :, None], x[:, None, :]]
    # The 75th percentile of a 21 x 21 neighborhood against its darkest central pixel.
    values = patch.reshape(len(indices), -1)
    background = np.partition(values, 330, axis=1)[:, 330].astype(np.float32)
    contrast = background - patch[:, 9:12, 9:12].min(axis=(1, 2))
    result[indices] = np.minimum((contrast - 5) / 9, (35 - contrast) / 10).clip(0, 1)
    return result


def _preserve_annotation_bias(
    boxes: np.ndarray, bias: np.ndarray, side: int, scale: float, transpose: bool, flip_x: bool, flip_y: bool
) -> np.ndarray:
    """Keep a systematic annotation offset fixed in sensor coordinates after a flip or transpose."""
    transformed = bias[[1, 0, 3, 2]] if transpose else bias.copy()
    if flip_x:
        transformed[0] *= -1
    if flip_y:
        transformed[1] *= -1
    boxes[:, :2] += (bias[:2] - transformed[:2]) * scale
    boxes[:, 2:4] *= bias[2:] / transformed[2:]
    return boxes[((boxes[:, :2] >= 0) & (boxes[:, :2] < side)).all(axis=1)]


class CenterCrops(Dataset):
    """Sample independent crops by index, preserving the same stream across worker counts."""

    def __init__(
        self,
        data: Path,
        synthetic: list[Path],
        *,
        count: int,
        crop_size: int,
        seed: int,
        faint_fraction: float = 0,
        faint_gain: float = 0,
        annotation_bias: list[float] | None = None,
        level_probability: float = 0,
        veil_probability: float = 0,
    ) -> None:
        if count < 1 or seed < 0 or crop_size % 2 or not 32 <= crop_size <= int(SIDE * 0.92):
            raise ValueError("Use a positive crop count, nonnegative seed and even crop size in [32, 942].")
        if not 0 <= faint_fraction <= 1 or not np.isfinite(faint_gain) or faint_gain < 0:
            raise ValueError("Use a faint crop fraction in [0, 1] and a finite nonnegative gain.")
        self.faint_fraction, self.faint_gain = faint_fraction, faint_gain
        if not (level_probability >= 0 and veil_probability >= 0 and level_probability + veil_probability <= 1):
            raise ValueError("Use nonnegative intensity probabilities with a sum no greater than 1.")
        self.level_probability, self.veil_probability = level_probability, veil_probability
        self.bias = None
        if annotation_bias is not None:
            bias = np.asarray(annotation_bias, dtype=np.float64)
            if bias.shape != (4,) or not np.isfinite(bias).all() or (bias[2:] <= 0).any():
                raise ValueError("Expected annotation offsets in pixels and positive width and height ratios.")
            self.bias = bias
        self.count, self.side, self.seed = count, crop_size, seed
        self.sources, self.sha256 = load_training_frames(data, synthetic)
        if faint_fraction or faint_gain:
            if not self.sources[2]:
                raise ValueError("Provide additional simulations with --synthetic for faint particle training.")
            for domain, group in enumerate(self.sources):
                for i, (image, boxes) in enumerate(group):
                    signal = _faint_weights(image, boxes) if domain == 2 else np.zeros(len(boxes), np.float32)
                    group[i] = image, np.column_stack((boxes, signal))
        weights = np.array([0.35, 0.10, 0.55]) * [bool(g) for g in self.sources]
        self.edges = np.cumsum(weights) / weights.sum()

    def __len__(self) -> int:
        return self.count

    def _change_intensity(self, crop: np.ndarray, index: int) -> np.ndarray:
        """Vary the black level or reduce contrast towards a robust background estimate."""
        rng = np.random.default_rng((self.seed + 1637) * 1_000_000 + index)
        choice = rng.random()
        if choice < self.level_probability:
            return crop + np.float32(rng.uniform(-5, 5))
        if choice < self.level_probability + self.veil_probability:
            mix = np.float32(rng.uniform(0.05, 0.20))
            return crop * (np.float32(1) - mix) + mix * np.median(crop[::4, ::4])
        return crop

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed * 1_000_000 + index)
        domain = np.searchsorted(self.edges, rng.random(), side="right")
        group = self.sources[domain]
        image, labels = group[rng.integers(len(group))]
        side = self.side
        edge = side if rng.random() < 0.58 else round(side / rng.uniform(0.92, 1.08))
        origin = rng.integers(0, SIDE + 1 - edge, size=2)
        if rng.random() < 0.25:
            axis = 0 if rng.random() < 0.5 else 1
            origin[axis] = 0 if rng.random() < 0.5 else SIDE - edge
        if domain == 2 and self.faint_fraction and len(labels):
            # Keep the streams for orientation, brightness and scale unchanged.
            position = np.random.default_rng((self.seed + 991) * 1_000_000 + index)
            if position.random() < self.faint_fraction:
                eligible = np.flatnonzero(labels[:, 4] >= 0.5)
                if len(eligible):
                    center = np.rint(labels[position.choice(eligible), :2]).astype(int)
                    margin = min(16, (edge - 1) // 2)
                    origin = (center - position.integers(margin, edge - margin, size=2)).clip(0, SIDE - edge)
        x, y = origin
        crop = image[y : y + edge, x : x + edge]
        boxes = labels.copy()
        boxes[:, :2] -= origin
        boxes = boxes[((boxes[:, :2] >= 0) & (boxes[:, :2] < edge)).all(axis=1)]
        # Simulated coordinates use integer pixel centers. Experimental boxes use continuous edges.
        shift = 0.5 if domain else 0.0
        if edge != side:
            crop = cv2.resize(crop, (side, side), interpolation=cv2.INTER_LINEAR)
            boxes[:, :2] = (boxes[:, :2] + shift) * (side / edge) - shift
            boxes[:, 2:4] *= side / edge
        transpose, flip_x, flip_y = rng.integers(2, size=3).astype(bool)
        if transpose:
            crop = crop.T
            boxes = boxes[:, [1, 0, 3, 2, *range(4, boxes.shape[1])]]
        if flip_x:
            crop = crop[:, ::-1]
            boxes[:, 0] = side - 2 * shift - boxes[:, 0]
        if flip_y:
            crop = crop[::-1]
            boxes[:, 1] = side - 2 * shift - boxes[:, 1]
        if not domain and self.bias is not None:
            boxes = _preserve_annotation_bias(boxes, self.bias, side, side / edge, transpose, flip_x, flip_y)
        if boxes.shape[1] == 5:
            boxes[:, 4] *= self.faint_gain
        crop = np.ascontiguousarray(crop, dtype=np.float32)
        if rng.random() < 0.75:
            crop = crop * rng.uniform(0.88, 1.12) + rng.uniform(-2, 2)
        # A completely blank crop at the normalization midpoint becomes all zero.
        # An all-zero batch can overflow the backward pass through stacked BatchNorm layers.
        if rng.random() < 0.10 or (crop[0, 0] == 48 and (crop == 48).all()):
            crop += rng.standard_normal((side, side), dtype=np.float32) * rng.uniform(0.25, 1.5)
        if self.level_probability or self.veil_probability:
            crop = self._change_intensity(crop, index)
        return torch.from_numpy(crop.clip(0, 255)[None]), torch.from_numpy(boxes)


def collate_crops(batch):
    images, boxes = zip(*batch, strict=True)
    frame_ids = torch.arange(len(images)).repeat_interleave(torch.tensor([len(b) for b in boxes]))
    return torch.stack(images), torch.cat(boxes), frame_ids
