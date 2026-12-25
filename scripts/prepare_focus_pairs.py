"""Capture the original focus and four competing peaks from a frozen dual-camera pipeline."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from holod3.artifacts import sha256_file
from scripts.prepare_phase_diameter import PhaseExtractor, capture_with_features, prepare
from scripts.train_phase_diameter import decode
from src.depth.axial import axial_features
from src.depth.pairwise import FEATURES
from src.detection.complex_focus import ComplexFocus, refocused_patch
from src.detection.pair_focus import comparison_features, geometry, mask_statistics
from src.diam.inference import predict_diameter_batch
from src.diam.model import PhaseAreaDiameterNet, load_model
from src.evaluation.evaluate_pipeline import load_truth, match_frame

ALTERNATIVES = 4


class RecordingFocus(ComplexFocus):
    """Keep the original per-candidate predictions, including those evaluated in the second batch."""

    def finish(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.outputs = self.scores.new_full((*self.scores.shape, 4), torch.nan)
        return super().finish()

    def _rescore(self, source: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        output = super()._rescore(source, table)
        self.outputs[source, table] = output
        return output

    def challengers(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve pending scores after the original choice. Never replace a previously scored peak."""
        indices, scores = self.candidates()
        row = self.local.rows
        selected = self.outputs[row, self.choice]
        eligible = (selected[:, 2] < 6) & (torch.isfinite(scores).sum(1) >= ALTERNATIVES + 1)
        used = row[eligible]
        missing = ~torch.isfinite(self.outputs[row[:, None], indices, 0])
        source, rank = (eligible[:, None] & missing & torch.isfinite(scores)).nonzero(as_tuple=True)
        if len(source):
            self._rescore(source, indices[source, rank])
        values = self.outputs[used[:, None], indices[used], 0]
        values.masked_fill_(~torch.isfinite(scores[used]), -torch.inf)
        values.scatter_(1, self.picked[used, None], -torch.inf)
        ranks = values.argsort(dim=1, descending=True, stable=True)[:, :ALTERNATIVES]
        return used, indices[used].gather(1, ranks)


@contextmanager
def observe(module: torch.nn.Module, select):
    """Read auxiliary outputs without running the frozen model a second time."""
    outputs = []
    hook = module.register_forward_hook(lambda _module, _args, result: outputs.append(select(result)))
    try:
        yield outputs
    finally:
        hook.remove()


class Recorder:
    def __init__(self, engine: PhaseExtractor, weights: Path) -> None:
        if engine.axial is None or not isinstance(engine.focus, RecordingFocus) or engine.focus.cache is None:
            raise ValueError("Focus comparison requires cached complex depth and axial correction")
        self.engine = engine
        self.focus = engine.focus
        self.axial = engine.axial
        self.device = engine.setup.initial_transfer.device
        model, self.norm, self.scale, _ = load_model(weights.resolve(), self.device)
        if not isinstance(model, PhaseAreaDiameterNet):
            raise ValueError("Expected the frozen phase diameter checkpoint")
        self.area = model.eval().to(memory_format=torch.channels_last)

    def measurements(
        self, crops: torch.Tensor, order: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        """Use calibrated diameters from the ordinary batch path and retain the same occupancy map."""
        diam = np.empty(len(crops), dtype=np.float32)
        sigma = np.empty_like(diam)
        with observe(self.area.head, lambda logits: mask_statistics(logits[:, 0].float())) as moments:
            for start in range(0, len(order), 512):
                part = order[start : start + 512]
                batch = crops[torch.as_tensor(part, device=self.device)]
                diam[part], sigma[part], _, _ = predict_diameter_batch(self.area, batch, self.norm, self.scale)
        inverse = torch.as_tensor(np.argsort(order), device=self.device)
        stats = tuple(torch.cat(blocks)[inverse] for blocks in zip(*moments, strict=True))
        return torch.from_numpy(diam).to(self.device), torch.from_numpy(sigma).to(self.device), stats

    def describe(self, row, col, before, after, size, crops, order, meta):
        focus = self.focus
        d, sigma, masks = self.measurements(crops, order)
        values = comparison_features(
            focus.scores[row, col], focus.outputs[row, col], before, after, size, d, sigma, masks, meta[row],
        )
        return torch.cat((values, focus.slices[col, None].float(), after[:, None]), dim=1)

    def alternatives(self, row: torch.Tensor, col: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        focus = self.focus
        spectrum = torch.fft.fft2(focus._patch(row, col))
        coarse = focus.slices[col]
        raw = focus.outputs[row, col]
        initial = (coarse + raw[:, 1] / 100).clamp(focus.first, focus.last)
        info = axial_features(initial, coarse, focus.scores[row, col], raw[:, 0], meta[row, 3].float())

        def refocus(plane: torch.Tensor) -> torch.Tensor:
            return refocused_patch(spectrum, focus.local.valid[row], plane - coarse, focus.local.phase, True)

        with observe(self.axial, lambda out: out[1]) as size:
            shift = self.axial.predict(refocus(initial), info)
        after = (initial + shift / 100).clamp(focus.first, focus.last)
        return self.describe(row, col, initial, after, torch.cat(size), refocus(after), np.arange(len(row)), meta)

    @torch.inference_mode()
    def frame(self, rows: pd.DataFrame, frequency: torch.Tensor) -> dict[str, np.ndarray] | None:
        """Capture all detections before matching. The original diameter batches are sorted by depth."""
        e, focus = self.engine, self.focus
        with observe(self.axial, lambda out: out[1]) as size:
            encoded, z, _ = capture_with_features(rows, focus, frequency, e.gaps, e.transfers, self.axial)
        used, cols = focus.challengers()
        if not len(used):
            return None
        meta = geometry(rows, self.device)
        pos = torch.as_tensor(z / 100 + 1, device=self.device, dtype=torch.float32)
        first = (focus.slices[focus.choice] + focus.offset).clamp(focus.first, focus.last)
        primary = self.describe(
            focus.local.rows, focus.choice, first, pos, torch.cat(size), decode(torch.from_numpy(encoded).to(self.device)),
            np.argsort(np.rint(z / 100 + 1), kind="stable"), meta,
        )
        row = used[:, None].expand_as(cols).flatten()
        alt = [
            self.alternatives(r, c, meta)
            for r, c in zip(row.split(384), cols.flatten().split(384), strict=True)
        ]
        all_peaks = torch.cat((primary[used, None], torch.cat(alt).reshape(len(used), ALTERNATIVES, -1)), dim=1)
        if not torch.isfinite(all_peaks).all():
            raise ValueError("Non-finite focus measurements")
        x = all_peaks.cpu().numpy()
        return {
            "detection_index": used.cpu().numpy(),
            "values": x[:, :, :len(FEATURES)],
            "planes": x[:, :, -2],
            "depth_um": (x[:, :, -1].astype(np.float64) - 1) * 100,
            "attributes": meta[used, :3].float().cpu().numpy(),
        }


def labelled(
    rows: pd.DataFrame, truth: pd.DataFrame, observations: dict[str, np.ndarray],
) -> dict[str, np.ndarray] | None:
    """Match the full detection table first. Restrict to measured peaks only after assignment."""
    by_row = {p: t for t, p, _ in match_frame(truth, rows, 8.0)}
    keep = [i for i, row in enumerate(observations["detection_index"]) if row in by_row]
    if not keep:
        return None
    results = {name: value[keep] for name, value in observations.items()}
    indices = [by_row[row] for row in results["detection_index"]]
    results["truth_um"] = truth.iloc[indices][["z_um", "diameter_um"]].to_numpy(dtype=np.float64)
    return results


@torch.inference_mode()
def extract(args: argparse.Namespace) -> None:
    if torch.device(args.device).type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
    engine = prepare(args, RecordingFocus)
    if (args.slice_step, args.max_candidates) != (16, 13):
        raise ValueError("Expected 16-slice spacing and 13 candidate peaks")
    recorder = Recorder(engine, args.diameter_checkpoint)
    truth = load_truth(args.dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = []
    diameter_sha = sha256_file(args.diameter_checkpoint)
    for frame, role, record, rows, frequency in engine.frames(args.rois):
        measurements = recorder.frame(rows, frequency)
        if measurements is None:
            continue
        data = labelled(rows, truth[truth.frame == frame], measurements)
        if data is None:
            continue
        path = args.output / f"{frame:06d}.npz"
        np.savez(path, **data)
        manifest.append(dict(
            **engine.source,
            diameter_sha256=diameter_sha,
            frame=frame, split=role, profile=path.name,
            rows=len(data["values"]), detections=len(rows),
            primary_sha256=sha256_file(record.primary),
            secondary_sha256=sha256_file(record.secondary),
            profile_sha256=sha256_file(path),
        ))
    if not manifest:
        raise ValueError("No matched detections with five eligible focus measurements")
    pd.DataFrame(manifest).to_csv(args.output / "manifest.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--rois", type=Path, required=True, help="Measured ROI CSV in original detector order.")
    parser.add_argument("--splits", type=Path, required=True, help="CSV with frame and split (train or valid).")
    parser.add_argument("--depth-checkpoint", type=Path, required=True)
    parser.add_argument("--axial-correction", type=Path, required=True)
    parser.add_argument("--diameter-checkpoint", type=Path, required=True)
    parser.add_argument("--cache-mib", type=int, default=1024)
    parser.add_argument("--fused-radial-reductions", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.set_defaults(slice_step=16, max_candidates=13)
    extract(parser.parse_args())


if __name__ == "__main__":
    main()
