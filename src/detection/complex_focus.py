"""Select separated radial peaks in one pass and refocus a particle's complex field."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch

from holod3.config import validate_complex_options
from src.depth.complex import SpatialRefiner, candidate_features, encode_wave
from src.depth.radial import RadialRanker
from src.detection.field_cache import ComplexFieldCache
from src.detection.local_focus import CROP, HALO, SIDE, LocalFocus, patch_intensity
from src.detection.radial_focus import RadialFocus

if TYPE_CHECKING:
    from src.common.cuda_radial import CudaRadialReductions
    from src.detection.pair_focus import PairFocus

REFOCUS_BATCH = 512
PEAKS = 3
EXCLUSION = 16  # Each selected peak suppresses neighbours within 1,600 um.


def peak_capacity(slices: list[int] | list[float]) -> int:
    """An exact upper bound on the raw rank of the third separated peak."""
    if not slices or any(a >= b for a, b in zip(slices, slices[1:])):
        raise ValueError("Expected strictly increasing depth slices")
    # Each earlier choice can remove at most this many entries, including itself.
    # The final step to the last acquired plane may be shorter than the others.
    window = max(bisect_right(slices, z + EXCLUSION) - bisect_left(slices, z - EXCLUSION) for z in slices)
    return min(len(slices), 1 + (PEAKS - 1) * window)


def centre_offsets(rows: pd.DataFrame) -> np.ndarray:
    """Box centre in four-pixel mask cells and segmentation centre in pixels, relative to crop centre."""
    segment = rows[["seg_xc", "seg_yc"]].to_numpy(dtype=np.float64)
    box = rows[["xc", "yc"]].to_numpy(dtype=np.float64)
    origin = np.rint(segment - CROP / 2) + (CROP - 1) / 2
    values = np.concatenate(((box - origin) / 4, segment - origin), axis=1).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite complex depth centre offsets")
    return values


def refocused_patch(
    spectrum: torch.Tensor, valid: torch.Tensor, delta: torch.Tensor, phase: torch.Tensor, include_phase: bool,
    *, kernels: CudaRadialReductions | None = None, count: torch.Tensor | None = None,
) -> torch.Tensor:
    """Propagate a cached patch to a fractional plane and discard its halo."""
    if kernels is not None and torch.is_inference_mode_enabled():
        field = torch.fft.ifft2(kernels.shift_spectrum(spectrum, delta, phase))
        if include_phase and count is not None:
            return kernels.refocused_channels(field, valid, count)
    else:
        field = torch.fft.ifft2(spectrum * torch.exp(1j * delta[:, None, None] * phase))
    intensity = patch_intensity(field, valid)
    if not include_phase:
        return intensity
    patch = field[:, HALO:-HALO, HALO:-HALO]
    if kernels is not None and torch.is_inference_mode_enabled():
        return kernels.align_wave(patch, valid, intensity)
    encoded = encode_wave(patch, valid)
    return torch.cat((intensity[:, None], (encoded.float() - 128) / 120), dim=1)


class ComplexFocus(RadialFocus):
    """Retain a short list of patches or a bounded field stack for conditional candidate expansion."""

    def __init__(
        self,
        model: RadialRanker,
        local: LocalFocus,
        slices: list[int] | list[float],
        refiner: SpatialRefiner,
        margin: float,
        *,
        cache_mib: int = 0,
        max_candidates: int = PEAKS,
    ):
        super().__init__(model, local, slices)
        if not model.condition or not np.isfinite(margin) or margin < 0:
            raise ValueError("Complex depth requires detector conditions and a nonnegative score margin")
        self.refiner = refiner
        self.margin = margin
        validate_complex_options("complex", cache_mib, max_candidates)
        self.max_candidates = max_candidates
        self.cache = ComplexFieldCache(local, len(slices), cache_mib) if cache_mib else None
        capacity = peak_capacity(slices)
        self.capacity = capacity if self.cache is None else len(slices)
        self.first, self.last = slices[0], slices[-1]
        self.kernels: CudaRadialReductions | None = None
        self.aperture_counts: torch.Tensor | None = None
        self.patches = local.fields.new_empty(0)
        self.evaluated = 0
        self.shared_fft_rows = 0
        self.pair: PairFocus | None = None

    def begin_frame(self, x: torch.Tensor, y: torch.Tensor, rows: pd.DataFrame) -> None:
        if len(rows) != len(x) or x.ndim != 1 or x.shape != y.shape:
            raise ValueError("Expected one pair of crop origins per detection")
        super().begin_frame(x, y, rows)
        # Apertures depend only on the measured position within this frame. A 64 px
        # crop contains at most 4096 valid samples. The empty-mask divisor is one.
        self.aperture_counts = (
            self.local.valid.sum((1, 2), dtype=torch.int32).clamp_min_(1)
            if self.kernels is not None and torch.is_inference_mode_enabled() else None
        )
        if self.pair is not None:
            self.pair_rows = rows
        n, k = len(x), self.capacity
        self.centres = torch.as_tensor(centre_offsets(rows), device=x.device)
        self.scores = torch.full((n, k), -torch.inf, device=x.device)
        self.sizes = torch.zeros_like(self.scores)
        if self.cache is not None:
            self.cache.begin(self.local)
            self.ids = torch.arange(k, device=x.device).expand(n, -1)
            return
        self.patches.resize_(n, k, SIDE, SIDE)
        self.ids = torch.full((n, k), -1, device=x.device, dtype=torch.long)
        self.slots = torch.arange(k, device=x.device).expand(n, -1).clone()

    def _record(self, logits: torch.Tensor, start: int, shift: int) -> None:
        n, length = logits.shape[:2]
        k = self.capacity
        local = self.local
        if self.cache is not None:
            valid = torch.isfinite(logits).all(dim=-1)
            part = slice(start, start + length)
            self.scores[:, part] = logits[..., 0].masked_fill(~valid, -torch.inf)
            self.sizes[:, part] = logits[..., 1]
            return
        if self.kernels is not None and k <= 32:
            self.kernels.retain_peaks(
                logits.contiguous(),
                self.scores,
                self.sizes,
                self.ids,
                self.slots,
                local.fields,
                local.xx,
                local.yy,
                self.patches,
                start,
                shift,
            )
            return
        valid = torch.isfinite(logits).all(dim=2)
        scores = torch.cat((self.scores, logits[..., 0].masked_fill(~valid, -torch.inf)), dim=1)
        sizes = torch.cat((self.sizes, logits[..., 1]), dim=1)
        planes = torch.arange(start, start + length, device=logits.device)
        ids = torch.cat((self.ids, planes.expand(n, -1)), dim=1)
        order = scores.argsort(dim=1, descending=True, stable=True)
        retained = order[:, :k]
        fresh = retained >= k
        # There is exactly one discarded old slot per retained new patch.
        discarded = order[:, k:].sort(1).values
        free = discarded.gather(1, (fresh.cumsum(1) - 1).clamp_min(0))
        self.slots = self.slots.gather(1, torch.where(fresh, free, retained))
        self.scores = scores.gather(1, retained)
        self.sizes = sizes.gather(1, retained)
        self.ids = ids.gather(1, retained)
        particles, positions = fresh.nonzero(as_tuple=True)
        # Limit the temporary gather even when every candidate changes at once.
        for i in range(0, len(particles), 256):
            row = particles[i : i + 256]
            pos = positions[i : i + 256]
            field = retained[row, pos] - k + shift
            self.patches[row, self.slots[row, pos]] = local.fields[field[:, None, None], local.yy[row], local.xx[row]]

    def candidates(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sorted table positions and scores. Unavailable choices have score minus infinity."""
        if self.processed != len(self.slices):
            raise RuntimeError("Missing coarse depth planes")
        if not torch.isfinite(self.scores).any(dim=1).all():
            raise ValueError("No finite coarse focus score for one or more particles")
        if (
            self.cache is not None and self.kernels is not None and torch.is_inference_mode_enabled()
            and self.slices.dtype == torch.int32
            and self.scores.dtype == torch.float32 and len(self.slices) <= 128 and self.max_candidates <= 13
        ):
            # Only a complete field cache has one column per slice, in acquisition order.
            return self.kernels.rank_peaks(self.scores, self.slices, self.max_candidates, EXCLUSION)
        z = self.slices[self.ids.clamp_min(0)]
        remaining = self.scores.clone()
        indices, scores = [], []
        for _ in range(self.max_candidates):
            value, top = remaining.max(1, keepdim=True)
            indices.append(top)
            scores.append(value)
            remaining.masked_fill_((z - z.gather(1, top)).abs() <= EXCLUSION, -torch.inf)
        return torch.cat(indices, dim=1), torch.cat(scores, dim=1)

    def _sharpness(self, fields: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Optional five-point aperture scan at -800, -400, 0, 400 and 800 um."""
        local = self.local
        contrast, index = (patch_intensity(fields, valid).flatten(1) @ local.filters).max(1)
        radius = local.radii[index]
        reduce = self.kernels.sharpness if self.kernels is not None else local.gradient_scores
        parts = []
        for start in range(0, len(fields), 128):
            part = slice(start, start + 128)
            spectrum = torch.fft.fft2(fields[part])
            scan = torch.fft.ifft2(spectrum[:, None] * local.transfers[None, ::4])
            parts.append(reduce(scan, valid[part], radius[part]))
        curve = torch.cat(parts).clamp_min_(1e-10).log_()
        delta = curve - curve.amax(1, keepdim=True)
        offset = (delta * 4).softmax(1) @ local.offsets[::4].float()
        extra = torch.stack((contrast / 2 - 1, radius / 12 - 1, curve.mean(1) / 3, offset / 4), dim=1)
        return torch.cat((delta, delta[:, :-1] - delta[:, 1:], extra), dim=1)

    def _can_fetch(self, rows: torch.Tensor, planes: torch.Tensor) -> bool:
        return (
            self.cache is not None and self.kernels is not None and torch.is_inference_mode_enabled()
            and len(rows) <= 65535 and self.cache.written == len(self.cache.fields)
            and self.cache.xx.dtype == self.cache.yy.dtype == rows.dtype == planes.dtype == torch.long
        )

    def _patch(self, row: torch.Tensor, column: torch.Tensor) -> torch.Tensor:
        if self._can_fetch(row, column):
            assert self.cache is not None and self.kernels is not None
            return self.kernels.cached_crop(self.cache.fields, self.cache.xx, self.cache.yy, row, column)
        if self.cache is not None:
            return self.cache.gather(row, column)
        return self.patches[row, self.slots[row, column]]

    def _rescore(self, source: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        self.evaluated += len(source)
        result = []
        for start in range(0, len(source), 512):
            batch = slice(start, start + 512)
            row, col = source[batch], table[batch]
            if not self.refiner.scan and self.aperture_counts is not None and self._can_fetch(row, col):
                assert self.cache is not None and self.kernels is not None
                wave = self.kernels.cached_crop(
                    self.cache.fields, self.cache.xx, self.cache.yy, row, col,
                    valid=self.local.valid, count=self.aperture_counts,
                )
                scan = None
            else:
                valid = self.local.valid[row]
                if self.cache is not None and not self.refiner.scan:
                    centre = self.cache.gather(row, col, centre_only=True)
                    scan = None
                else:
                    fields = self._patch(row, col)
                    centre = fields[:, HALO:-HALO, HALO:-HALO]
                    scan = self._sharpness(fields, valid) if self.refiner.scan else None
                if self.kernels is not None and torch.is_inference_mode_enabled():
                    wave = self.kernels.align_wave(centre, valid)
                else:
                    wave = encode_wave(centre, valid)
            variables = candidate_features(self.condition[row], self.scores[row, col], self.sizes[row, col])
            result.append(self.refiner(wave, variables, self.centres[row], scan))
        output = torch.cat(result)
        if not torch.isfinite(output).all():
            raise ValueError("Non-finite complex depth prediction")
        return output

    def finish(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Preserve the initial evaluation order and revisit low-quality results only when requested."""
        indices, scores = self.candidates()
        rows = self.local.rows
        if not len(rows):
            self.choice = rows
            self.picked = rows
            self.quality = self.offset = self.best
            return self.slices[rows], self.best
        ambiguous = scores[:, 0] - scores[:, 1] < self.margin
        extra, rank = (ambiguous[:, None] & torch.isfinite(scores[:, 1:PEAKS])).nonzero(as_tuple=True)
        source = torch.cat((rows, extra))
        ranks = torch.cat((torch.zeros_like(rows), rank + 1))
        values = scores.new_full((*scores.shape, 4), -torch.inf)
        values[source, ranks] = self._rescore(source, indices[source, ranks])
        self.picked = values[:, :, 0].argmax(1)
        if self.max_candidates > PEAKS:
            # Threshold is on the pre-sigmoid quality signal. Never use an
            # unavailable plane, or recompute a candidate in a different batch.
            uncertain = values[rows, self.picked, 2] < 2.0
            pending = ~torch.isfinite(values[..., 0]) & torch.isfinite(scores)
            source, ranks = (uncertain[:, None] & pending).nonzero(as_tuple=True)
            if len(source):
                values[source, ranks] = self._rescore(source, indices[source, ranks])
                self.picked = values[:, :, 0].argmax(1)
        if self.pair is not None:
            self.picked = self.pair.choose(self, indices, scores, values, self.pair_rows)
        selected = values[rows, self.picked]
        winner = indices[rows, self.picked]
        self.choice = self.ids[rows, winner]
        self.best = self.scores[rows, winner]
        self.local.raw_score = selected[:, 0]
        self.offset = selected[:, 1] / 100
        self.quality = selected[:, 2].sigmoid()
        self.local.best_field = self._patch(rows, winner)
        return self.slices[self.choice], self.best

    def winning_spectra(self) -> tuple[torch.Tensor, ...] | None:
        """Share up to two forward FFT batches (72 MiB) between the two axial passes for one frame."""
        fields = self.local.best_field
        if not 0 < len(fields) <= 2 * REFOCUS_BATCH:
            return None
        return tuple(torch.fft.fft2(batch) for batch in fields.split(REFOCUS_BATCH))

    def refocus(
        self, coarse: torch.Tensor, *, include_phase: bool = False, shift_slices: torch.Tensor | None = None,
        spectra: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shift relative to the measured plane. Always propagate from the original winning field."""
        positions = (coarse + self.offset).clamp(self.first, self.last)
        if shift_slices is not None:
            if shift_slices.shape != positions.shape:
                raise ValueError("Expected one axial shift per selected plane")
            positions = (positions + shift_slices).clamp(self.first, self.last)
        if spectra is not None:
            if tuple(t.shape for t in spectra) != tuple(t.shape for t in self.local.best_field.split(REFOCUS_BATCH)):
                raise ValueError("Expected one spectrum per winning field in the original batch order")
            if shift_slices is not None:
                self.shared_fft_rows += len(coarse)
        counts = self.aperture_counts if include_phase and self.kernels is not None else None
        crops = []
        for index, start in enumerate(range(0, len(coarse), REFOCUS_BATCH)):
            part = slice(start, start + REFOCUS_BATCH)
            delta = positions[part] - coarse[part]
            spectrum = spectra[index] if spectra is not None else torch.fft.fft2(self.local.best_field[part])
            crops.append(refocused_patch(
                spectrum, self.local.valid[part], delta, self.local.phase, include_phase, kernels=self.kernels,
                count=counts[part] if counts is not None else None,
            ))
        empty_shape = (0, 3, CROP, CROP) if include_phase else (0, CROP, CROP)
        return positions, torch.cat(crops) if crops else positions.new_empty(empty_shape)
