"""Streaming plane selection with one look-ahead plane for contextual scoring."""

from __future__ import annotations

import pandas as pd
import torch

from src.depth.radial import PROFILE_SIZE, RadialProfiles, RadialRanker, radial_conditions
from src.detection.local_focus import LocalFocus, patch_intensity


class RadialFocus:
    """Keep the last field until its right neighbour is available in the next block.

    Slot zero carries that field. The other slots hold the current block. Only
    the winning complex patch for each particle persists across all blocks.
    """

    def __init__(self, model: RadialRanker, local: LocalFocus, slices: list[int] | list[float]):
        if len(local.fields) < 2 or not slices:
            raise ValueError("Radial scoring needs a field block and at least one plane")
        self.model = model
        self.local = local
        self.profiles = RadialProfiles(local.fields.device)
        # A scaled scan can end between reference planes. Keep that exact endpoint for ranking and refocus.
        dtype = torch.float32 if any(isinstance(z, float) for z in slices) else torch.int32
        self.slices = torch.tensor(slices, device=local.fields.device, dtype=dtype)

    def begin_frame(self, x: torch.Tensor, y: torch.Tensor, rows: pd.DataFrame) -> None:
        self.local.begin_frame(x, y)
        self.condition = torch.as_tensor(radial_conditions(rows), device=x.device) if self.model.condition else None
        self.best = torch.full((len(x),), -torch.inf, device=x.device)
        self.choice = torch.zeros_like(x, dtype=torch.long)
        self.history: torch.Tensor | None = None
        self.processed = 0

    def score_block(self, crops: torch.Tensor) -> None:
        """Score all but the last new plane, or all remaining planes at the end."""
        count, particles = crops.shape[:2]
        self.score_profiles(self.profiles.extract(crops).view(count, particles, PROFILE_SIZE))

    def score_profiles(self, profiles: torch.Tensor) -> None:
        """Accept either Torch or CUDA features in plane-major order."""
        if profiles.ndim != 3 or profiles.shape[1:] != (len(self.best), PROFILE_SIZE):
            raise ValueError("Expected radial profiles with shape (planes, particles, 64)")
        count = len(profiles)
        stop = self.processed + count
        last = stop == len(self.slices)
        if not 1 <= count < len(self.local.fields) or stop > len(self.slices):
            raise ValueError("Unexpected number of coarse fields")
        desc = profiles.transpose(0, 1)
        features = desc if self.history is None else torch.cat((self.history, desc), dim=1)
        # One previously unscored field and, where available, its left neighbour.
        pending = int(self.history is not None)
        start = max(0, self.processed - 1)
        length = count + pending - int(not last)
        if length:
            first = features.shape[1] - count - pending
            logits = self.model(features, self.condition)[:, first : first + length]
            self._record(logits, start, 1 - pending)
        if not last:
            # A one-particle view can already be contiguous. The CUDA writer
            # reuses its buffer, so the two boundary profiles must own their data.
            self.history = features[:, -2:].clone(memory_format=torch.contiguous_format)
            self.local.fields[0].copy_(self.local.fields[count])
        self.processed = stop

    def _record(self, logits: torch.Tensor, start: int, shift: int) -> None:
        """Map the scored part of a block to the corresponding complex fields."""
        scores = logits[..., 0]
        values, idx = scores.masked_fill(~torch.isfinite(scores), -torch.inf).max(dim=1)
        improve = values > self.best
        slot = idx + shift
        patch = self.local.fields[slot[:, None, None], self.local.yy, self.local.xx]
        self.local.best_field = torch.where(improve[:, None, None], patch, self.local.best_field)
        self.best = torch.where(improve, values, self.best)
        self.choice = torch.where(improve, idx + start, self.choice)

    def finish(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Choose a local aperture from the winning patch, independent of the neural score."""
        if self.processed != len(self.slices):
            raise RuntimeError("Missing coarse depth planes")
        local = self.local
        intensity = patch_intensity(local.best_field, local.valid)
        radius = (intensity.flatten(1) @ local.filters).argmax(1)
        local.best_radius = local.radii[radius]
        local.raw_score = self.best
        return self.slices[self.choice], self.best
