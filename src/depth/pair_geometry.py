"""Optional second comparison of the same three foci using the relative positions of their masks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from src.depth import mask_overlap
from src.depth.pairwise import FEATURES

POLICY = {"min_diameter_um": 100, "margin": 1, "alternatives": 2}
OVERLAP_POLICY = {**POLICY, "margin": 2}
MEASUREMENTS = (*FEATURES, "conf", "box", "offset", "roi", "rank", "depth", "shift", "signed_offset",
                "radial_size", "axial_size", "size", "log_box", "log_roi", "log_aspect", "prior_logit", "prior_win")
RELATIVE = (
    "gap", "relative_gap", "clearance_inner", "clearance_outer", "radius_difference", "gap_ratio", "direction",
    "box_along", "seg_along", "box_along_norm", "seg_along_norm", "box_cross", "seg_cross", "alignment",
    "alignment_cross", "alignment_norm", "parallel_span", "perpendicular_span",
)
PER_MASK = (
    "box_side", "segment_side", "fitted_dist", "fitted_max", "box_edge", "box_edge_norm",
    "excess_max", "excess_min", "error_mean", "error_max",
)
COLUMNS = (
    *(f"{part}_{name}" for part in ("delta", "left", "right") for name in MEASUREMENTS), *RELATIVE,
    *(f"{part}_{name}" for part in ("first", "second") for name in PER_MASK), "towards", "min_dx_max", "min_dx_min",
)
OVERLAP_COLUMNS = COLUMNS + mask_overlap.COLUMNS
DIAMETER = MEASUREMENTS.index("diameter")
TREES = 128
DEPTH = 5


def _opposite_order() -> tuple[np.ndarray, np.ndarray]:
    # Exchanging the two candidates reverses the axis joining their centres. Only signed
    # projections, differences and directed displacements change sign along that axis.
    names = list(OVERLAP_COLUMNS)
    for first, second, fields in (
        ("left", "right", MEASUREMENTS), ("first", "second", PER_MASK),
        ("first_disk", "second_disk", mask_overlap.DISK),
        ("first_exposed", "second_exposed", mask_overlap.EXPOSED),
    ):
        for field in fields:
            a, b = OVERLAP_COLUMNS.index(f"{first}_{field}"), OVERLAP_COLUMNS.index(f"{second}_{field}")
            names[a], names[b] = names[b], names[a]
    signed = {
        "radius_difference", "gap_ratio", "box_along", "seg_along", "box_along_norm", "seg_along_norm",
        "alignment", "alignment_norm", "first_box_side", "first_segment_side", "second_box_side",
        "second_segment_side", "towards",
    }
    sign = [-1 if field.startswith("delta_") or field in signed else 1 for field in OVERLAP_COLUMNS]
    return np.array([OVERLAP_COLUMNS.index(name) for name in names], dtype=np.intp), np.array(sign, dtype=np.float32)


_OPPOSITE, _SIGN = _opposite_order()


class GeometryBatch(NamedTuple):
    depth: torch.Tensor
    shift: torch.Tensor
    size: torch.Tensor
    mask: torch.Tensor


@dataclass
class GeometryInputs:
    """One incumbent and two rivals per row, in their initial comparison order."""

    values: np.ndarray
    winner: np.ndarray
    centre: np.ndarray
    segment: np.ndarray
    box: np.ndarray
    locations: np.ndarray
    masks: np.ndarray | None = None

    def directions(self, *, overlap: bool = False) -> np.ndarray:
        """Reuse forward measurements for both orders. The trainer computes each order independently."""
        forward = self.matrix(False, overlap=overlap)
        n, width = forward.shape
        both = np.empty((2 * n, width), dtype=np.float32)
        both[:n] = forward
        np.take(forward, _OPPOSITE[:width], axis=1, out=both[n:], mode="clip")
        both[n:] *= _SIGN[:width]
        return both

    def matrix(self, reverse: bool, *, overlap: bool = False) -> np.ndarray:
        """Compare the incumbent with each rival in both directions along their line of centres."""
        i = np.arange(len(self.winner))[:, None]
        prior = self.winner[:, None]
        rivals = (prior + np.array([1, 2])) % 3
        left, right = np.broadcast_arrays(prior, rivals) if reverse else np.broadcast_arrays(rivals, prior)
        u, v = self.values[i, left], self.values[i, right]
        p, q = self.locations[i, left], self.locations[i, right]
        d1, d2 = u[:, :, DIAMETER] / 20, v[:, :, DIAMETER] / 20
        xy, seg, wh = self.centre[:, None], self.segment[:, None], self.box[:, None]
        delta = p - q
        gap = mask_overlap.distance(delta).clip(1e-4)
        unit = delta / gap[:, :, None]
        mid = (p + q) * 0.5

        def along(x):
            return x[..., 0] * unit[..., 0] + x[..., 1] * unit[..., 1]

        def across(x):
            return abs(x[:, :, 0] * unit[:, :, 1] - x[:, :, 1] * unit[:, :, 0])

        box_axis = along(xy - mid)
        segment_axis = along(seg - mid)
        alignment = along(xy - seg)
        metrics = [
            gap, gap / (d1 + d2).clip(0.25), gap - abs(d1 - d2), gap - (d1 + d2), d1 - d2, (d1 - d2) / gap,
            abs(unit[:, :, 0]), box_axis, segment_axis, box_axis / gap, segment_axis / gap,
            across(xy - mid), across(seg - mid), alignment, across(xy - seg), alignment / gap,
            (wh * abs(unit)).sum(2), abs(wh * unit[:, :, [1, 0]]).sum(2),
        ]
        for point, radius in ((p, d1), (q, d2)):
            shift = abs(xy - point)
            inside = wh * 0.5 - shift
            excess = shift + radius[:, :, None] - wh * 0.5
            scaled = shift / wh
            nearest = np.minimum(inside[..., 0], inside[..., 1])
            ex, ey = excess[..., 0], excess[..., 1]
            metrics.extend([
                along(xy - point), along(seg - point), mask_overlap.distance(scaled), np.maximum(scaled[..., 0], scaled[..., 1]),
                nearest, nearest / radius.clip(0.25), np.maximum(ex, ey), np.minimum(ex, ey),
                (abs(ex) + abs(ey)) * 0.5, np.maximum(abs(ex), abs(ey)),
            ])
        projection = delta * np.sign(xy - seg)
        margin = np.minimum(abs(xy - p), abs(xy - q))
        metrics.extend((projection.sum(2), margin.max(2), margin.min(2)))
        parts = [u - v, u, v, np.stack(metrics, axis=2)]
        if overlap:
            if self.masks is None or self.masks.shape != (len(self.winner), 3, 16, 16):
                raise ValueError("Missing phase masks for the overlap comparison")
            extra = mask_overlap.overlap_features(
                xy, seg, wh, p, q, d1, d2, self.masks[i, left], self.masks[i, right],
            )
            parts.append(extra)
        points = np.concatenate(parts, axis=2, dtype=np.float32)
        return points.reshape(-1, points.shape[2])


def geometry_inputs(
    rows: pd.DataFrame, features: torch.Tensor, meta: torch.Tensor, ranks: torch.Tensor,
    raw: torch.Tensor, radial_size: torch.Tensor, margins: torch.Tensor, winner: torch.Tensor,
    batches: list[GeometryBatch], *, positions: np.ndarray | None = None,
) -> GeometryInputs:
    """Use the existing phase masks and candidate measurements without an extra propagation or CNN pass."""
    # Gather only the six detector coordinates. A full pandas row slice copies
    # all intermediate fields even though the other values come from the GPU.
    coords = np.column_stack([rows[k].to_numpy(np.float64) for k in ("xc", "yc", "seg_xc", "seg_yc", "w", "h")])
    if positions is not None:
        coords = coords[positions]
    n = len(coords)
    xy, seg, wh = coords[:, :2], coords[:, 2:4], coords[:, 4:6]
    if not np.isfinite(wh).all() or (wh <= 0).any():
        raise ValueError("Focus geometry requires finite positive detection widths and heights")
    aspect = np.log(wh[:, 0].clip(0.1) / wh[:, 1].clip(0.1))
    # The training profiles stored the CPU sigmoid probabilities at half precision.
    depth, shift, size, mask = (
        (part[0] if len(part) == 1 else torch.cat(part)).detach().cpu().reshape(n, 3, *part[0].shape[1:])
        for part in zip(*batches, strict=True)
    )
    masks = mask.sigmoid().half().float().numpy()
    axis = np.arange(16, dtype=np.float32) * 4 + 1.5
    loc = np.stack([masks.sum(2) @ axis, masks.sum(3) @ axis], axis=2) / masks.sum((2, 3)).clip(1e-7)[:, :, None]
    loc = loc + np.rint(seg - 32)[:, None, :]
    values = features.detach().cpu().numpy()
    extra = np.broadcast_to(meta[:, :4].detach().cpu().numpy()[:, None, :], (n, 3, 4))
    spatial = raw.detach().cpu().numpy().reshape(n, 3, 4)
    d = values[:, :, DIAMETER].clip(0.1)
    prior = winner.detach().cpu().numpy()
    logits = np.column_stack((np.zeros(n), margins.detach().cpu().numpy()))
    rest = [
        ranks.detach().cpu().numpy() + 1, depth.numpy(), shift.numpy(), spatial[:, :, 1],
        radial_size.detach().cpu().numpy(), size.numpy(), spatial[:, :, 3],
        np.log(d / extra[:, :, 1].clip(1.0)), np.log(d / extra[:, :, 3].clip(1.0)),
        np.broadcast_to(abs(aspect[:, None]), d.shape), logits, np.arange(3)[None, :] == prior[:, None],
    ]
    x = np.concatenate((values, extra, np.stack(rest, axis=2)), axis=2, dtype=np.float32)
    return GeometryInputs(x, prior, xy, seg, wh, loc, masks)


@dataclass
class GeometryDecision:
    previous_rank: np.ndarray
    compared: np.ndarray
    margin: np.ndarray

    @classmethod
    def initial(cls, rank: torch.Tensor) -> GeometryDecision:
        return cls(rank.cpu().numpy() + 1, np.zeros(len(rank), dtype=bool), np.zeros(len(rank), dtype=np.float64))


class GeometryRanker:
    """Evaluate a finite depth-five ensemble and retain the training order of all float64 additions."""

    def __init__(self, obj: dict, *, overlap: bool = False):
        self.overlap = overlap
        self.policy = OVERLAP_POLICY if overlap else POLICY
        names = OVERLAP_COLUMNS if overlap else COLUMNS
        self.width = len(names)
        if (
            not isinstance(obj, dict) or obj.get("kind") != "classifier" or obj.get("columns") != list(names)
            or obj.get("depth") != DEPTH or obj.get("bias") != 0.0
            or not isinstance(obj.get("trees"), list) or len(obj["trees"]) != TREES
        ):
            raise ValueError("Invalid focus geometry ensemble or feature order")
        # Convert a sparse export to a complete tree. Replicate early leaves to a uniform depth.
        n = 2**DEPTH
        self.columns = np.zeros((TREES, n - 1), np.int32)
        self.limits = np.zeros((TREES, n - 1), np.float64)
        self.leaves = np.zeros((TREES, n), np.float64)
        for k, tree in enumerate(obj["trees"]):
            self._load_tree(k, tree)
        trees = np.arange(TREES, dtype=np.intp)[None, :]
        self.node_offset = trees * (n - 1)
        self.leaf_offset = trees * n - (n - 1)

    def _load_tree(self, k: int, tree: list) -> None:
        if not isinstance(tree, list) or not 1 <= len(tree) <= 27:
            raise ValueError("Invalid focus geometry tree size")
        seen = set()
        stack = [(0, 0, 0)]
        while stack:
            i, position, depth = stack.pop()
            if i in seen or i < 0 or i >= len(tree):
                raise ValueError("Invalid focus geometry tree links")
            seen.add(i)
            node = tree[i]
            if not isinstance(node, list) or len(node) != 5:
                raise ValueError("Invalid focus geometry node")
            col, threshold, left, right, weight = node
            if (
                any(type(v) is not int for v in (col, left, right))
                or any(type(v) not in (int, float) or not -1e30 <= v <= 1e30 for v in (threshold, weight))
            ):
                raise ValueError("Invalid focus geometry data")
            if col == -1:
                if left != i or right != i or abs(weight) > 100:
                    raise ValueError("Invalid focus geometry leaf")
                width = 2 ** (DEPTH - depth)
                start = (position + 1) * width - 2**DEPTH
                self.leaves[k, start : start + width] = weight
            else:
                if depth >= DEPTH or not 0 <= col < self.width or weight != 0:
                    raise ValueError("Invalid focus geometry split")
                self.columns[k, position] = col
                self.limits[k, position] = threshold
                stack.extend(((left, 2 * position + 1, depth + 1), (right, 2 * position + 2, depth + 1)))
        if len(seen) != len(tree):
            raise ValueError("Unreachable focus geometry node")

    def scores(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 2 or x.shape[1] != self.width or not np.isfinite(x).all():
            raise ValueError("Expected finite focus geometry features")
        # Tree links and columns are checked at load time. Flat offsets let np.take avoid
        # broadcasting two advanced indices at every level. Keep the original float64 cutoffs.
        row = np.arange(len(x), dtype=np.intp)[:, None] * x.shape[1]
        root = np.take(x, self.columns[:, 0], axis=1, mode="clip")
        node = 1 + (root > self.limits[:, 0]).astype(np.intp)
        flat = x.ravel()
        for _ in range(1, DEPTH):
            index = node + self.node_offset
            column = np.take(self.columns, index, mode="clip")
            right = np.take(flat, row + column, mode="clip") > np.take(self.limits, index, mode="clip")
            node = 2 * node + 1 + right
        values = np.take(self.leaves, node + self.leaf_offset, mode="clip")
        np.cumsum(values, axis=1, out=values)
        return values[:, -1].copy()

    def choose(self, data: GeometryInputs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compare only large incumbents. Ties and margins at or below the cutoff retain the winner."""
        prior = data.winner
        i = np.arange(len(prior))
        active = data.values[i, prior, DIAMETER] > self.policy["min_diameter_um"]
        choice = prior.copy()
        margin = np.zeros(len(prior), dtype=np.float64)
        if active.any():
            masks = data.masks[active] if self.overlap and data.masks is not None else None
            subset = GeometryInputs(data.values[active], prior[active], data.centre[active], data.segment[active],
                                    data.box[active], data.locations[active], masks)
            features = subset.directions(overlap=self.overlap)
            forward, reverse = self.scores(features).reshape(2, -1, 2)
            scores = (forward - reverse) * 0.5
            margin[active] = scores.max(1)
            choice[active] = np.where(
                margin[active] > self.policy["margin"], (prior[active] + scores.argmax(1) + 1) % 3, prior[active],
            )
        return choice, active, margin
