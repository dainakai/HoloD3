"""Store the measured field and propagation halo, discarding unused FFT padding."""

from __future__ import annotations

import torch

from src.detection.local_focus import CROP, HALO, LocalFocus


class ComplexFieldCache:
    """Bounded stack of complex64 fields used by the optional complex depth path."""

    def __init__(self, local: LocalFocus, planes: int, limit_mib: int):
        if type(limit_mib) is not int or limit_mib < 1 or planes < 1:
            raise ValueError("Expected a positive complex field budget and plane count")
        # Keep an extra margin beyond the 48-pixel half-patch. This permits a
        # measured centre slightly outside the sensor, even at an image corner.
        side = min(local.side, local.image_size + 2 * CROP)
        self.offset = (local.side - side) // 2
        self.margin = local.margin - self.offset
        self.region = slice(self.offset, self.offset + side)
        required = planes * side * side * 8
        if required > limit_mib * 2**20:
            raise ValueError(f"Complex field stack requires {required} bytes, exceeding the {limit_mib} MiB limit")
        self.fields = local.fields.new_empty((planes, side, side))
        self.input_side = local.side
        self.scale = 1.0 / local.side**2
        self.written = 0

    def begin(self, local: LocalFocus) -> None:
        self.written = 0
        self.xx = local.xx - self.offset
        self.yy = local.yy - self.offset
        side = self.fields.shape[-1]
        if self.input_side != side and (
            ((self.xx < 0) | (self.xx >= side)).any() | ((self.yy < 0) | (self.yy >= side)).any()
        ):
            raise ValueError("A detection's propagation halo is outside the cached field")

    def store(self, field: torch.Tensor, *, normalized: bool = False) -> torch.Tensor:
        """Copy the central field, applying 1/N only for an unnormalized inverse FFT."""
        if self.written >= len(self.fields):
            raise RuntimeError("Too many inverse FFT fields")
        if (
            field.shape != (self.input_side, self.input_side)
            or field.device != self.fields.device
            or field.dtype != torch.complex64
        ):
            raise ValueError("Expected a full complex64 field on the cache device")
        entry = self.fields[self.written]
        region = field[self.region, self.region]
        if normalized:
            entry.copy_(region)
        else:
            torch.mul(region, self.scale, out=entry)
        self.written += 1
        return entry

    def gather(
        self, rows: torch.Tensor, planes: torch.Tensor, *, centre_only: bool = False,
    ) -> torch.Tensor:
        """Skip the propagation halo when a candidate only needs the measured crop."""
        if self.written != len(self.fields):
            raise RuntimeError("Missing cached inverse FFT fields")
        if centre_only:
            return self.fields[planes[:, None, None], self.yy[rows, HALO:-HALO, :], self.xx[rows, :, HALO:-HALO]]
        return self.fields[planes[:, None, None], self.yy[rows], self.xx[rows]]
