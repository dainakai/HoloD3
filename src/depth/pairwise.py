"""A shallow tree ensemble that compares two foci for a single detection."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from holod3.artifacts import sha256_file

if TYPE_CHECKING:
    from src.depth.pair_geometry import GeometryRanker

PAIR_FORMAT = "phase_pair_v1"
GEOMETRY_FORMAT = "phase_pair_geometry_v1"
OVERLAP_FORMAT = "phase_pair_overlap_v2"
TREE_DEPTH = 5
N_TREES = 96
FEATURES = (
    "radial", "model", "quality", "abs_offset", "abs_correction", "sigma", "relative",
    "abs_roi", "abs_box", "diameter", "det_dist", "seg_dist", "det_norm", "seg_norm",
    "size_softness", "spread", "asymmetry", "core", "delta_axial", "axial_box",
)
COLUMNS = tuple(f"{part}_{name}" for part in ("delta", "left", "right") for name in FEATURES) + (
    "gap", "conf", "box", "seg_offset",
)


def read_comparison(path: Path) -> tuple[dict, GeometryRanker | None]:
    """Unpack the same base comparator and optional geometry model for inference and training."""
    if path.stat().st_size > 2 * 1024**2:
        raise ValueError("Pair checkpoint too large")
    obj = json.loads(path.read_text(encoding="utf-8"))
    geometry = None
    if isinstance(obj, dict) and obj.get("format") in (GEOMETRY_FORMAT, OVERLAP_FORMAT):
        from src.depth.pair_geometry import OVERLAP_POLICY, POLICY, GeometryRanker

        overlap = obj["format"] == OVERLAP_FORMAT
        if obj.get("policy") != (OVERLAP_POLICY if overlap else POLICY):
            raise ValueError("Unsupported focus geometry policy")
        geometry = GeometryRanker(obj.get("geometry"), overlap=overlap)
        obj = obj.get("comparison")
    if not isinstance(obj, dict) or obj.get("format") != PAIR_FORMAT:
        raise ValueError("Invalid focus pair checkpoint or feature order")
    return obj, geometry


class PairRanker:
    """Evaluate all depth-five trees in parallel. The two directions share one set of weights."""

    def __init__(
        self, path: Path, device: torch.device, *, depth: Path, axial: Path, diameter: Path,
    ) -> None:
        obj, self.geometry = read_comparison(path)
        if obj.get("columns") != list(COLUMNS):
            raise ValueError("Invalid focus pair checkpoint or feature order")
        if obj.get("parents") != [sha256_file(p) for p in (depth, axial, diameter)]:
            raise ValueError("Focus comparison requires its original depth, axial and phase diameter models")
        if obj.get("policy") != {"quality_gate": 6, "alternatives": 2, "margin": 0}:
            raise ValueError("Unsupported focus comparison policy")

        def matrix(name: str, width: int, *, integer: bool = False) -> torch.Tensor:
            values = np.asarray(obj.get(name))
            allowed = "iu" if integer else "fiu"
            if values.shape != (N_TREES, width) or values.dtype.kind not in allowed or not np.isfinite(values).all():
                raise ValueError(f"Invalid focus comparison {name}")
            return torch.as_tensor(values, device=device, dtype=torch.long if integer else torch.float64)

        n = 2**TREE_DEPTH
        self.columns = matrix("feature", n - 1, integer=True)
        if (self.columns < 0).any() or (self.columns >= len(COLUMNS)).any():
            raise ValueError("Invalid focus comparison feature index")
        self.thresholds = matrix("threshold", n - 1)
        self.weights = matrix("leaves", n)
        if self.weights.abs().max() > 100:
            raise ValueError("Invalid focus comparison leaf weight")
        self.tree = torch.arange(N_TREES, device=device)[None]

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """Return a logit for each row using a complete breadth-first representation."""
        if x.ndim != 2 or x.shape[1] != len(COLUMNS) or not torch.isfinite(x).all():
            raise ValueError("Expected finite focus comparison features")
        row = torch.arange(len(x), device=x.device)[:, None]
        node = torch.zeros((len(x), N_TREES), device=x.device, dtype=torch.long)
        for _ in range(TREE_DEPTH):
            column = self.columns[self.tree, node]
            right = x[row, column] > self.thresholds[self.tree, node]
            node = node * 2 + 1 + right
        return self.weights[self.tree, node - (2**TREE_DEPTH - 1)].sum(1)

    def margins(self, values: torch.Tensor, planes: torch.Tensor, attributes: torch.Tensor) -> torch.Tensor:
        """Compare each of two challengers with the original choice, keeping exact ties unchanged."""
        n = len(values)
        if values.shape != (n, 3, len(FEATURES)) or planes.shape != (n, 3) or attributes.shape != (n, 3):
            raise ValueError("Expected one original focus and two alternatives per detection")
        alt = values[:, 1:]
        base = values[:, :1].expand_as(alt)
        gap = (planes[:, 1:] - planes[:, :1]).abs().unsqueeze(2)
        extra = attributes[:, None, :].expand(-1, 2, -1)
        both = [torch.cat((a - b, a, b, gap, extra), dim=2) for a, b in ((alt, base), (base, alt))]
        logits = self.scores(torch.cat(both).reshape(-1, len(COLUMNS))).reshape(2, n, 2)
        # Match the training-time clipping of probabilities to [1e-9, 1-1e-9].
        limit = np.log((1.0 - 1e-9) / 1e-9)
        forward, backward = logits.clamp(-limit, limit).unbind(0)
        return (forward - backward) * 0.5
