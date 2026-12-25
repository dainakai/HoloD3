"""Compare a particle's phase masks across separated depth hypotheses before the final refocus."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch

from src.depth.axial import AxialRefiner, axial_features
from src.depth.pair_geometry import GeometryBatch, GeometryDecision, GeometryInputs, geometry_inputs
from src.depth.pairwise import PairRanker
from src.detection.complex_focus import refocused_patch
from src.diam.inference import phase_mask_moments
from src.diam.model import PhaseAreaDiameterNet

if TYPE_CHECKING:
    from src.detection.complex_focus import ComplexFocus


def mask_statistics(logits: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Moments in the original 64 px crop and measures of mask compactness."""
    centre = phase_mask_moments(logits)
    mask = logits.sigmoid()
    mass = mask.sum((1, 2)).clamp_min(1e-6)
    axis = torch.arange(16, device=logits.device) * 4 + 1.5
    dx = axis[None, None, :] - centre[:, 0, None, None]
    dy = axis[None, :, None] - centre[:, 1, None, None]
    xx = (mask * dx.square()).sum((1, 2)) / mass
    yy = (mask * dy.square()).sum((1, 2)) / mass
    xy = (mask * dx * dy).sum((1, 2)) / mass
    size = xx + yy
    spread = (size + 1) / (mass * (8 / math.pi) + 1)
    asymmetry = ((xx - yy).square() + 4 * xy.square()).clamp_min(0).sqrt() / (size + 1)
    core = (mask * (mask >= 0.8)).sum((1, 2)) / mass
    return centre, spread, asymmetry, core


def geometry(rows: pd.DataFrame, device: torch.device) -> torch.Tensor:
    """Keep the same pitch recovery and pixel centres as final diameter inference."""
    a = rows[["diameter_um", "diameter_px", "w", "h", "conf", "xc", "yc", "seg_xc", "seg_yc"]].to_numpy(np.float64)
    if not np.isfinite(a).all():
        raise ValueError("Expected finite detection geometry for focus comparison")
    roi, pixels, w, h, conf = a[:, :5].T
    pitch = np.divide(roi, pixels, out=np.full(len(rows), 10.0), where=pixels > 0)
    box = np.maximum((w + h) * 0.5 * pitch, 1)
    origin = np.rint(a[:, 7:] - 32)
    offset = np.linalg.norm(a[:, 5:7] - a[:, 7:], axis=1)
    return torch.as_tensor(np.column_stack((conf, box, offset, roi, a[:, 5:7] - origin, a[:, 7:] - origin)), device=device)


def comparison_features(
    radial: torch.Tensor,
    outputs: torch.Tensor,
    initial: torch.Tensor,
    corrected: torch.Tensor,
    size: torch.Tensor,
    diameter: torch.Tensor,
    sigma: torch.Tensor,
    moments: tuple[torch.Tensor, ...],
    info: torch.Tensor,
) -> torch.Tensor:
    """Features shared by the four training challengers and the two used during inference."""
    score, offset, quality, _ = outputs.unbind(1)
    centre, spread, shape, core = moments
    det = torch.linalg.vector_norm(centre[:, :2] - info[:, 4:6], dim=1)
    seg = torch.linalg.vector_norm(centre[:, :2] - info[:, 6:8], dim=1)
    box = info[:, 1]
    radius = (box / 20).clamp_min(1)
    d = diameter.double()
    s = sigma.double()
    aux_log = size.double() + math.log(140)
    values = (
        radial, score, quality, offset.abs(), (corrected.double() - initial).abs() * 100, s, s / d,
        (d / info[:, 3].clamp_min(1)).log().abs(), (d / box).log().abs(), d, det, seg,
        det / radius, seg / radius, d * centre[:, 2], spread, shape, core, aux_log - d.log(), aux_log - box.log(),
    )
    return torch.stack(values, dim=1).float()


class PairFocus:
    def __init__(
        self, ranker: PairRanker, axial: AxialRefiner, area: PhaseAreaDiameterNet, scale: float,
        *, observe: Callable[[np.ndarray, GeometryInputs, np.ndarray], None] | None = None,
    ):
        self.observe = observe
        self.ranker = ranker
        self.axial = axial
        self.area = area
        self.scale = scale
        self.evaluated = 0
        self.review: GeometryDecision | None = None

    def features(
        self, focus: ComplexFocus, row: torch.Tensor, col: torch.Tensor, outputs: torch.Tensor, info: torch.Tensor,
        *, details: list[GeometryBatch] | None = None,
    ) -> torch.Tensor:
        """Use the same local propagation as the final estimate. No changes to the field cache."""
        patch = focus._patch(row, col)
        spectrum = torch.fft.fft2(patch)
        valid = focus.local.valid[row]
        counts = focus.aperture_counts if self.area.input_kernels is not None else None
        count = counts[row] if counts is not None else None
        coarse = focus.slices[col]
        radial = focus.scores[row, col]
        score, offset = outputs[:, 0], outputs[:, 1]
        initial = (coarse + offset / 100).clamp(focus.first, focus.last)
        aux = axial_features(initial, coarse, radial, score, info[:, 3].float())

        def view(plane: torch.Tensor) -> torch.Tensor:
            images = refocused_patch(
                spectrum, valid, plane - coarse, focus.local.phase, True, kernels=self.area.input_kernels, count=count,
            )
            images[:, 0].clamp_(0, 1).mul_(255).round_().div_(255)
            return images

        shift, size = self.axial(view(initial), aux)
        corrected = (initial + shift / 100).clamp(focus.first, focus.last)
        d, s, logits = self.area.measurement(view(corrected))
        if details is not None:
            details.append(GeometryBatch((corrected.double() - 1) * 100, shift, size, logits))
        return comparison_features(
            radial, outputs, initial, corrected, size, d, s.double() * self.scale, mask_statistics(logits), info,
        )

    def choose(
        self, focus: ComplexFocus, indices: torch.Tensor, scores: torch.Tensor, outputs: torch.Tensor,
        rows: pd.DataFrame,
    ) -> torch.Tensor:
        """Fill pending scores only for uncertain detections, retaining the original batch predictions."""
        original = focus.picked
        all_rows = focus.local.rows
        self.original = original
        geometry_model = self.ranker.geometry
        collect = geometry_model is not None or self.observe is not None
        self.review = GeometryDecision.initial(original) if geometry_model is not None else None
        self.margin = scores.new_zeros(len(original))
        self.eligible = (outputs[all_rows, original, 2] < 6) & (torch.isfinite(scores).sum(1) >= 3)
        used = all_rows[self.eligible]
        if not len(used):
            return original
        pending = ~torch.isfinite(outputs[:, :, 0]) & torch.isfinite(scores) & self.eligible[:, None]
        source, rank = pending.nonzero(as_tuple=True)
        if len(source):
            outputs[source, rank] = focus._rescore(source, indices[source, rank])
        contenders = outputs[used, :, 0]
        contenders.scatter_(1, original[used, None], -torch.inf)
        choices = contenders.argsort(dim=1, descending=True, stable=True)[:, :2]
        ranks = torch.cat((original[used, None], choices), dim=1)
        row = used[:, None].expand(-1, 3)
        col = indices[row, ranks]
        meta = geometry(rows, indices.device)
        features = []
        details: list[GeometryBatch] = []
        flat_row, flat_col = row.flatten(), col.flatten()
        raw = outputs[row, ranks].flatten(0, 1)
        for start in range(0, len(flat_row), 384):
            part = slice(start, start + 384)
            r = flat_row[part]
            args = (focus, r, flat_col[part], raw[part], meta[r])
            features.append(self.features(*args, details=details) if collect else self.features(*args))
        self.evaluated += len(flat_row)
        x = torch.cat(features).reshape(len(used), 3, -1)
        margins = self.ranker.margins(x, focus.slices[col].float(), meta[used, :3].float())
        change, best = margins.max(1)
        self.margin[used] = change.float()
        choice = torch.where(change > 0, best + 1, 0)
        if collect:
            positions = used.cpu().numpy()
            data = geometry_inputs(
                rows, x, meta[used], ranks, raw, focus.sizes[row, col], margins, choice, details, positions=positions,
            )
            if self.observe is not None:
                # Preserve the measured sub-slice depths before converting the model inputs to float32.
                depth = torch.cat([part.depth for part in details]).reshape(-1, 3).detach().cpu().numpy()
                self.observe(positions, data, depth)
            if geometry_model is not None and self.review is not None:
                selected, active, advantage = geometry_model.choose(data)
                self.review.previous_rank[positions] = ranks.gather(1, choice[:, None]).flatten().cpu().numpy() + 1
                self.review.compared[positions] = active
                self.review.margin[positions] = advantage
                choice = torch.as_tensor(selected, device=used.device)
        updated = original.clone()
        updated[used] = ranks.gather(1, choice[:, None]).squeeze(1)
        return updated
