"""Single-channel PyTorch detector for particle centers in MinIP images."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from holod3.center_shift import merge_shifted


def _conv(inputs: int, outputs: int, kernel: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(inplace=True),
    )


class _Residual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            _conv(channels, channels),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.layers(x) + x)


class _UpBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.project = _conv(inputs, outputs, 1)
        self.blend = nn.Sequential(_conv(2 * outputs, outputs), _Residual(outputs))

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        up = F.interpolate(self.project(x), size=skip.shape[-2:], mode="nearest")
        return self.blend(torch.cat((skip, up), dim=1))


class CenterDetector(nn.Module):
    """Predict a center heatmap, subpixel offsets and log box sizes at stride two."""

    def __init__(self, widths: Sequence[int], blocks: Sequence[int], quality: bool = False) -> None:
        super().__init__()
        if len(widths) != 4 or len(blocks) != 4:
            raise ValueError("The center detector needs four resolution levels.")
        a, b, c, d = widths
        # Keep all four samples of each 2 x 2 cell, including subpixel detail from tiny particles.
        self.stem = nn.Sequential(nn.PixelUnshuffle(2), _conv(4, a), *(_Residual(a) for _ in range(blocks[0])))
        self.down = nn.ModuleList(
            nn.Sequential(_conv(i, o, stride=2), *(_Residual(o) for _ in range(n)))
            for i, o, n in zip(widths[:-1], widths[1:], blocks[1:], strict=True)
        )
        self.up = nn.ModuleList([_UpBlock(d, c), _UpBlock(c, b), _UpBlock(b, a)])
        self.center = nn.Sequential(_conv(a, a), nn.Conv2d(a, 1, 1))
        self.box = nn.Sequential(_conv(a, a), nn.Conv2d(a, 5 if quality else 4, 1))

    def forward(self, x: Tensor) -> Tensor:
        stack = [self.stem((x - 48.0) / 24.0)]
        for layer in self.down:
            stack.append(layer(stack[-1]))
        x = stack.pop()
        for layer in self.up:
            x = layer(x, stack.pop())
        return torch.cat((self.center(x), self.box(x)), 1)


def _peaks(output: Tensor, limit: int) -> np.ndarray:
    """Return x, y, width, height and score for each local maximum in network pixels."""
    output = output.float()
    score = output[:, :1].sigmoid()
    if output.size(1) == 6:
        score = score * (0.4 + 0.6 * output[:, 5:6].sigmoid())

    # Equal adjacent scores are common with BF16. Use the argmax index to retain a
    # single peak on ties, instead of emitting the same particle multiple times.
    _, indices = F.max_pool2d(score, 3, 1, 1, return_indices=True)
    height, width = output.shape[-2:]
    cell_ids = torch.arange(height * width, device=output.device)
    peaks = score.flatten(1).masked_fill(indices.flatten(1) != cell_ids, -1.0)
    scores, ids = peaks.topk(min(limit, height * width))
    reg = output[:, 1:5].flatten(2).gather(2, ids[:, None, :].expand(-1, 4, -1)).transpose(1, 2)
    cells = torch.stack((ids % width, ids // width), -1)
    centers = 2 * (cells.float() + 0.5 + reg[:, :, :2].clamp(-1, 1))
    sizes = (reg[:, :, 2:].clamp(-3, 3).exp() * 12).clamp_min(1.0)
    lo = (centers - sizes * 0.5).clamp_min(0)
    hi = torch.minimum(centers + sizes * 0.5, output.new_tensor([2 * width, 2 * height]))
    return torch.cat(((lo + hi) / 2, hi - lo, scores.unsqueeze(-1)), dim=2).cpu().numpy()


def _discount_neighbors(rows: np.ndarray, strength: float) -> None:
    """Discount weaker peaks inside overlapping particle images. Rows are sorted by decreasing score."""
    count = len(rows)
    if count < 2:
        return
    side = np.sqrt(rows[:, 2] * rows[:, 3])
    order = np.argsort(rows[:, 0])
    x = rows[order, 0]
    # Find possible neighbors along x before computing Euclidean distances.
    # Only pairs closer than 0.7 times the sum of their radii can contribute.
    start = np.arange(1, count + 1)
    stop = np.searchsorted(x, x + 0.35 * (side[order] + side.max()) + 1.0)
    counts = stop - start
    left = np.repeat(np.arange(count), counts)
    if not left.size:
        return
    offsets = np.cumsum(counts) - counts
    right = start[left] + np.arange(len(left)) - offsets[left]
    a, b = order[left], order[right]
    scale = np.maximum(0.5 * (side[a] + side[b]), 1.0)
    dy = rows[a, 1] - rows[b, 1]
    keep = np.abs(dy) <= 0.7 * scale + 1e-4
    a, b = a[keep], b[keep]
    ratio = np.hypot(rows[a, 0] - rows[b, 0], dy[keep]) / scale[keep]
    penalty = strength * np.clip(1 - ratio / 0.7, 0, 1) ** 1.5
    # Use only the strongest penalty per peak, even in very crowded regions.
    decay = np.zeros(count, dtype=rows.dtype)
    np.maximum.at(decay, np.maximum(a, b), penalty)
    rows[:, 4] *= 1 - decay


def _align_small_boxes(rows: np.ndarray, strength: float) -> None:
    """Blend small boxes with the pixel edges used in the experimental annotations."""
    side = np.sqrt(rows[:, 2] * rows[:, 3])
    # Calibrate only well-defined boxes. A clipped sliver at the image border
    # could otherwise collapse when both edges round to the same pixel.
    active = (side < 12.0) & (rows[:, 2:4] > 1.0).all(axis=1)
    if not active.any():
        return
    centers = rows[active, :2]
    half = rows[active, 2:4] * 0.5
    # Use full strength up to 7 px and taper it to zero at 12 px.
    amount = strength * np.clip((12.0 - side[active, None]) / 5.0, 0.0, 1.0)
    lo, hi = centers - half, centers + half
    lo += amount * (np.rint(lo) - lo)
    hi += amount * (np.rint(hi) - hi)
    rows[active, :2] = (lo + hi) * 0.5
    rows[active, 2:4] = hi - lo


_PATCH_AXIS = np.linspace(-0.75, 0.75, 7, dtype=np.float32)
_PATCH_U, _PATCH_V = (part.ravel() for part in np.meshgrid(_PATCH_AXIS, _PATCH_AXIS))


def _refinement_features(image: np.ndarray, boxes: np.ndarray, *, edge_quality: bool) -> np.ndarray:
    """Sample a 7 x 7 patch with the same coordinates in training and inference."""
    x, y, w, h, score = boxes.T
    u = x[:, None] + w[:, None] * _PATCH_U
    v = y[:, None] + h[:, None] * _PATCH_V
    patch = cv2.remap(image, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    features = np.column_stack((np.log(np.sqrt(w * h) / 10.0), np.log(w / h), score, patch))
    if edge_quality:
        # Describe each edge continuously across integer pixel boundaries.
        half_size = 0.5 * boxes[:, 2:4]
        edges = np.column_stack((boxes[:, :2] - half_size, boxes[:, :2] + half_size))
        angle = (edges - np.rint(edges)) * np.float32(2 * np.pi)
        features = np.column_stack((features, np.sin(angle), np.cos(angle)))
    return features


class _BoxRefinement:
    """Estimate a bounded position and size correction from each particle's MinIP neighborhood."""

    SCALE = (0.25, 0.25, 0.04, 0.04)
    LIMIT = (0.45, 0.45, 0.10, 0.10)

    def __init__(self, state: dict) -> None:
        def array(values: object, shape: tuple[int, ...]) -> np.ndarray:
            a = np.asarray(values, dtype=np.float32)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Invalid box refinement parameters.")
            return a

        try:
            self.edge_quality = state["edge_quality"] if "edge_quality" in state else False
            if not isinstance(self.edge_quality, bool):
                raise ValueError("Expected a boolean for edge_quality.")
            self.quality_blend = state.get("quality_blend", 0.55)
            if (
                type(self.quality_blend) not in (float, int)
                or not 0 <= self.quality_blend <= 1
                or ("quality_blend" in state and not self.edge_quality)
            ):
                raise ValueError("Expected a quality head and a score weight in [0, 1].")
            self.inputs, self.outputs = (60, 5) if self.edge_quality else (52, 4)
            self.mean = array(state["mean"], (self.inputs,))
            self.std = array(state["std"], (self.inputs,))
            if (self.std <= 0).any():
                raise ValueError("Invalid scale.")
            self.paired = "second_layers" in state
            if self.paired and not self.edge_quality:
                raise ValueError("Paired regressors require box quality estimates.")
            width = 96 if self.paired else 48
            sizes = ((self.inputs, width), (width, width // 2), (width // 2, self.outputs))
            keys = ("layers", "second_layers") if self.paired else ("layers",)
            self.layers = []
            for key in keys:
                layers = [
                    (array(weight, (outputs, inputs)).T, array(bias, (outputs,)))
                    for (weight, bias), (inputs, outputs) in zip(state[key], sizes, strict=True)
                ]
                self.layers.append(layers)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid box refinement parameters.") from exc
        self.scale = np.array(self.SCALE, dtype=np.float32)
        self.limit = np.array(self.LIMIT, dtype=np.float32)

    @staticmethod
    def _predict(values: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        for i, (weight, bias) in enumerate(layers):
            values = values @ weight + bias
            if i < len(layers) - 1:
                np.maximum(values, 0.0, out=values)
        return values

    def apply(self, image: np.ndarray, rows: np.ndarray) -> None:
        """Refine intact boxes in network coordinates and optionally estimate box quality."""
        bounds = np.array(image.shape[::-1], dtype=np.float32)
        xy, size = rows[:, :2], rows[:, 2:4]
        intact = (xy - size * 0.5 > 0.5) & (xy + size * 0.5 < bounds - 0.5) & (size > 1.0)
        indices = np.flatnonzero(intact.all(axis=1) & (rows[:, 4] > 0.08))
        # Bound temporary memory and the height of the OpenCV remap destination.
        for start in range(0, len(indices), 1024):
            selected = indices[start : start + 1024]
            p = rows[selected]
            score = p[:, 4]
            features = _refinement_features(image, p, edge_quality=self.edge_quality)
            # Use fixed-size matrix products so a different confidence cutoff or
            # output cap cannot alter the rounding of a retained box.
            block = 64 if self.paired else 128
            values = np.zeros(((len(p) + block - 1) // block, block, self.inputs), dtype=np.float32)
            values.reshape(-1, self.inputs)[: len(p)] = np.clip((features - self.mean) / self.std, -5.0, 5.0)
            output = self._predict(values, self.layers[0])
            if self.paired:
                # Average offsets and quality logits before clipping or applying the sigmoid.
                output = 0.5 * (output + self._predict(values, self.layers[1]))
            prediction = output.reshape(-1, self.outputs)[: len(p)]
            change = np.clip(prediction[:, :4] * self.scale, -self.limit, self.limit)
            change *= np.clip((score[:, None] - 0.08) / 0.17, 0.0, 1.0)
            center = p[:, :2] + change[:, :2]
            half = 0.5 * p[:, 2:4] * np.exp(change[:, 2:])
            lo = np.maximum(center - half, 0.0)
            hi = np.minimum(center + half, bounds)
            rows[selected, :2] = 0.5 * (lo + hi)
            rows[selected, 2:4] = hi - lo
            if self.edge_quality:
                # Rank likely well-localized boxes first. The blend leaves every
                # score on the same side of the detector's 0.25 operating point.
                quality = 1.0 / (1.0 + np.exp(-np.clip(prediction[:, 4], -30.0, 30.0)))
                blend = self.quality_blend * np.clip((score - 0.25) / 0.20, 0.0, 1.0)
                rows[selected, 4] = score + blend * (0.25 + 0.75 * quality - score)


class CenterBackend:
    """Load a particle checkpoint with its training-set calibration, using only PyTorch."""

    def __init__(self, weights: Path, device: str) -> None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or state.get("schema") != "holod3_center_v1":
            raise ValueError("Expected a HoloD3 center detector checkpoint.")
        self.device = torch.device(f"cuda:{device}" if device.isdigit() else device)
        model = CenterDetector(**state["arch"])
        model.load_state_dict(state["state"], strict=True)
        self.model = model.eval().to(device=self.device, memory_format=torch.channels_last)
        self.refiner = _BoxRefinement(state["box_refinement"]) if "box_refinement" in state else None
        settings = state.get("inference", {})
        self.framewise = settings.get("framewise", False)
        if not isinstance(self.framewise, bool):
            raise ValueError("The center detector framewise setting must be a boolean.")
        self.correction = np.asarray(settings.get("correction", (0, 0, 1, 1)), dtype=np.float64)
        self.size_power = float(settings.get("size_power", 0.0))
        self.large_size_power = float(settings.get("large_size_power", 0.0))
        self.overlap_decay = float(settings.get("overlap_decay", 0.0))
        self.pixel_alignment = float(settings.get("pixel_alignment", 0.0))
        self.refine_after_shift = settings.get("refine_after_shift", False)
        if not isinstance(self.refine_after_shift, bool):
            raise ValueError("The center detector refine_after_shift setting must be a boolean.")
        if self.refine_after_shift and (not self.framewise or self.pixel_alignment):
            raise ValueError("Shifted inference requires framewise predictions without pixel alignment.")
        strengths = (self.size_power, self.large_size_power, self.overlap_decay, self.pixel_alignment)
        if (
            self.correction.shape != (4,)
            or not np.isfinite(self.correction).all()
            or (self.correction[2:] <= 0).any()
            or not all(0 <= p <= 1 for p in strengths)
        ):
            raise ValueError("Invalid center detector calibration.")
        self.bf16 = (
            settings.get("bf16", False)
            and self.device.type == "cuda"
            and torch.cuda.get_device_capability(self.device)[0] >= 8
        )

    @torch.inference_mode()
    def predict(
        self, images: list[np.ndarray], *, image_size: int, confidence: float, max_detections: int
    ) -> list[np.ndarray]:
        """Process prepared grayscale images or triplets. Return original-pixel xywh and score."""
        if not images:
            return []
        if image_size <= 0 or image_size % 2:
            raise ValueError("The center detector requires a positive even image size.")
        gray = [im if im.ndim == 2 else im[:, :, 0] for im in images]
        frames = [
            im if im.shape == (image_size, image_size) else cv2.resize(im, (image_size, image_size)) for im in gray
        ]
        rescore = self.refiner is not None and self.refiner.edge_quality
        if self.refine_after_shift and image_size > 48:
            # A one-pixel translation samples the other diagonal of each stride-two cell.
            # Retain weak proposals until the two views have been matched.
            floor = min(confidence, 0.02)
            limit = max(600, max_detections)
            proposals = []
            # Decode one pair at a time to bound memory and keep the same
            # peak-selection shape for individual images and partial batches.
            for frame in frames:
                shifted = cv2.copyMakeBorder(frame, 1, 0, 1, 0, cv2.BORDER_REPLICATE)[:-1, :-1]
                first, second = self._proposals(np.stack((frame, shifted)), floor, limit)
                second[:, :2] -= 1
                merged = merge_shifted(first, second, image_size)
                proposals.append(merged[merged[:, 4] >= floor][:limit])
        else:
            # The patch network can promote proposals above a custom cutoff.
            floor = min(confidence, 0.25) if rescore else confidence
            proposals = self._proposals(np.stack(frames), floor, max(600, max_detections))
        results = []
        for rows, image, frame in zip(proposals, gray, frames, strict=True):
            if not rescore:
                rows = rows[rows[:, 4] >= confidence][:max_detections]
            if self.refiner is not None:
                self.refiner.apply(frame, rows)
            if rescore:
                rows = rows[rows[:, 4] >= confidence]
                rows = rows[np.argsort(-rows[:, 4], kind="stable")[:max_detections]]
            h, w = image.shape
            rows[:, :4] *= np.array([w, h, w, h], dtype=np.float32) / image_size
            if self.pixel_alignment:
                _align_small_boxes(rows, self.pixel_alignment)
            results.append(rows)
        return results

    def _proposals(self, inputs: np.ndarray, floor: float, limit: int) -> list[np.ndarray]:
        """Decode and calibrate candidate boxes in network pixels before local refinement."""
        image_size = inputs.shape[-1]
        batch = torch.as_tensor(inputs[:, None], device=self.device, dtype=torch.float32)
        batch = batch.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            # A change in convolution batch size can move a BF16 peak across the
            # cutoff. Keep batch-one arithmetic for checkpoints validated that way,
            # then decode the whole batch with a single device-to-host copy.
            if self.framewise and len(inputs) > 1:
                output = torch.cat([self.model(frame) for frame in batch.split(1)], dim=0)
            else:
                output = self.model(batch)
        # Apply calibration before sorting and thresholding, including when callers
        # request just one result. A tiny high-scoring peak can move down the ranking.
        candidates = _peaks(output, limit)
        results = []
        for frame in candidates:
            valid = (frame[:, 4] >= floor) & (frame[:, 2:4].min(axis=1) > 0.5) & np.isfinite(frame).all(axis=1)
            rows = frame[valid]
            centers = rows[:, :2] + self.correction[:2]
            half = rows[:, 2:4] * (0.5 * self.correction[2:])
            lo = np.clip(centers - half, 0, image_size)
            hi = np.clip(centers + half, 0, image_size)
            rows[:, :2] = (lo + hi) / 2
            rows[:, 2:4] = hi - lo
            if self.size_power:
                scale = np.sqrt(rows[:, 2] * rows[:, 3]) / 10.0
                rows[:, 4] *= np.clip(scale, 0.15, 1.0) ** self.size_power
            rows = rows[(rows[:, 4] >= floor) & (rows[:, 2:4] > 0).all(axis=1)]
            rows = rows[np.argsort(-rows[:, 4], kind="stable")]
            if self.overlap_decay:
                _discount_neighbors(rows, self.overlap_decay)
                rows = rows[np.argsort(-rows[:, 4], kind="stable")]
            if self.large_size_power:
                scale = 10.0 / np.sqrt(rows[:, 2] * rows[:, 3])
                rows[:, 4] *= np.clip(scale, 0.2, 1.0) ** self.large_size_power
                rows = rows[np.argsort(-rows[:, 4], kind="stable")]
            results.append(rows[rows[:, 4] >= floor])
        return results
