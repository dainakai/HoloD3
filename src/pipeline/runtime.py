"""Small, shared runtime helpers for the executable inference pipeline."""

from __future__ import annotations

import gc
import json
import subprocess
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

from holod3.artifacts import sha256_file
from holod3.config import DETECTOR_WEIGHTS

if TYPE_CHECKING:
    from holod3.reconstruction import WavefrontCache


PIPELINE_DIR = Path(__file__).resolve().parent
SRC_DIR = PIPELINE_DIR.parent
DETECTION_DIR = SRC_DIR / "detection"


@contextmanager
def preload_detector_dependency(enabled: bool) -> Iterator[None]:
    """Overlap torchvision import with projection. Keep detector setup and prediction on the main thread."""
    if not enabled:
        yield
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector-import") as pool:
        ready = pool.submit(import_module, "torchvision")
        yield
        ready.result()


def find_repo_root(start: Path) -> Path:
    for path in (start, *start.parents):
        if (path / "pyproject.toml").is_file() and (path / "src").is_dir():
            return path
    raise RuntimeError(f"Could not find repository root from {start}")


REPO_ROOT = find_repo_root(Path(__file__).resolve())


def repo_path(path: Path) -> Path:
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (REPO_ROOT / expanded).resolve()


def portable_path(path: str | Path, *, run_dir: Path | None = None, acquisition_dir: Path | None = None) -> str:
    """Represent paths without embedding workstation roots in shareable output."""

    resolved = Path(path).expanduser().resolve()
    for prefix, root in (("run", run_dir), ("acquisition", acquisition_dir), ("repository", REPO_ROOT)):
        if root is None:
            continue
        try:
            relative = resolved.relative_to(root.resolve()).as_posix()
            return f"{prefix}:{relative or '.'}"
        except ValueError:
            pass
    return f"external:{resolved.name}"


def artifact_fingerprint(path: Path, *, run_dir: Path | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "id": portable_path(resolved, run_dir=run_dir),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def _portable_value(value: Any, *, run_dir: Path, acquisition_dir: Path) -> Any:
    if isinstance(value, dict):
        return {key: _portable_value(item, run_dir=run_dir, acquisition_dir=acquisition_dir) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable_value(item, run_dir=run_dir, acquisition_dir=acquisition_dir) for item in value]
    if isinstance(value, str) and Path(value).expanduser().is_absolute():
        return portable_path(value, run_dir=run_dir, acquisition_dir=acquisition_dir)
    return value


def sanitize_json_paths(path: Path, *, run_dir: Path, acquisition_dir: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    sanitized = _portable_value(payload, run_dir=run_dir, acquisition_dir=acquisition_dir)
    path.write_text(json.dumps(sanitized, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def display_command(command: list[str]) -> list[str]:
    displayed: list[str] = []
    for token in command:
        if token == command[0]:
            displayed.append("python")
        elif Path(token).expanduser().is_absolute():
            displayed.append(portable_path(token))
        else:
            displayed.append(token)
    return displayed


_INLINE_MODULES = {
    **{f"{backend}_raw_minip_detection": "raw_detect_best" for backend in DETECTOR_WEIGHTS},
    "measure_detection_roi_for_depth_input": "raw_detections_depth_input",
    "estimate_depth_and_slice_diameter_fused": "depth_and_slice_fused",
}


def _inline_module(name: str, command: list[str]):
    module = _INLINE_MODULES.get(name)
    if module is None or len(command) < 2 or Path(command[1]).resolve() != DETECTION_DIR / f"{module}.py":
        raise ValueError(f"Unexpected inline stage: {name}")
    return import_module(f"src.detection.{module}")


def run_overlapped_detection(
    detector: list[str], roi: list[str], steps: list[dict[str, object]], *, backend: str = "yolo",
) -> None:
    """Charge concurrent work to detection and only the additional wall time to ROI."""
    detector_step = f"{backend}_raw_minip_detection"
    name = "measure_detection_roi_for_depth_input"
    shown = display_command(roi)
    started = time.perf_counter()
    module = _inline_module(name, roi)
    print(json.dumps({"event": "step_start", "step": name, "command": shown}), flush=True)

    def detect(publish: Callable[[int], None]) -> None:
        run_step(detector_step, detector, steps, inline=True, on_batch=publish)

    module.overlap_detection(detect, roi[2:])
    elapsed = time.perf_counter() - started - float(steps[-1]["elapsed_sec"])
    steps.append({
        "step": name, "elapsed_sec": elapsed, "command": shown, "inline": True,
        "overlapped_with": detector_step,
    })
    print(json.dumps({"event": "step_done", "step": name, "elapsed_sec": round(elapsed, 3)}), flush=True)


def run_step(
    name: str, command: list[str], steps: list[dict[str, object]], *,
    inline: bool = False, wavefront_cache: WavefrontCache | None = None,
    on_batch: Callable[[int], None] | None = None,
) -> None:
    if on_batch is not None and (not inline or _INLINE_MODULES.get(name) != "raw_detect_best"):
        raise ValueError("Only the inline detector can publish batches")
    if wavefront_cache is not None and (not inline or name != "estimate_depth_and_slice_diameter_fused"):
        raise ValueError("Only the inline depth stage can consume wavefronts")
    started = time.perf_counter()
    shown_command = display_command(command)
    print(json.dumps({"event": "step_start", "step": name, "command": shown_command}), flush=True)
    if inline:
        execute = _inline_module(name, command).main
        if on_batch is not None:
            execute(command[2:], on_batch=on_batch)
        elif wavefront_cache is None:
            execute(command[2:])
        else:
            execute(command[2:], wavefront_cache=wavefront_cache)
        # The detector and predictor retain references to each other. Release
        # their tensors before allocating the reconstruction workspaces.
        if _INLINE_MODULES.get(name) == "raw_detect_best":
            gc.collect()
    else:
        subprocess.run(command, cwd=REPO_ROOT, check=True)
    elapsed = time.perf_counter() - started
    steps.append({"step": name, "elapsed_sec": elapsed, "command": shown_command, "inline": inline})
    print(json.dumps({"event": "step_done", "step": name, "elapsed_sec": round(elapsed, 3)}), flush=True)
