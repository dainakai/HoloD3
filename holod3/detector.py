"""MinIP particle detection with selectable backends."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from holod3.config import PipelineConfig, resolve_asset_path
from holod3.rfdetr_backend import load_rfdetr, particle_boxes


@dataclass(frozen=True)
class Detection:
    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    image_width: int
    image_height: int

    @property
    def center_x(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def center_y(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def to_dict(self) -> dict[str, int | float]:
        value = asdict(self)
        value.update(
            center_x=self.center_x,
            center_y=self.center_y,
            width=self.width,
            height=self.height,
        )
        return value


def contrast_stretch_0_75_to_255(image: np.ndarray, input_max: int = 75) -> np.ndarray:
    """Apply the validated production MinIP detector contrast transform."""

    if input_max <= 0:
        raise ValueError("input_max must be positive")
    values = np.clip(image.astype(np.float32), 0, float(input_max))
    return (values * (255.0 / float(input_max))).astype(np.uint8)


def prepare_minip(image: np.ndarray, input_max: int = 75, *, single_channel: bool = False) -> np.ndarray:
    """Apply the MinIP contrast range. Single-channel input can be returned without copying."""
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Expected a grayscale, BGR, or BGRA image; got shape {image.shape}")
    if input_max != 255 or gray.dtype != np.uint8:
        gray = contrast_stretch_0_75_to_255(gray, input_max=input_max)
    return gray if single_channel else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _natural_key(path: Path) -> list[str | int]:
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", path.name)]


@dataclass(frozen=True)
class DetectionArrays:
    """One frame of predictions in original image pixels, ready for CSV export."""

    xyxy: np.ndarray
    xywh: np.ndarray
    scores: np.ndarray
    classes: np.ndarray


class ParticleDetector:
    """Lazy-loading direct Python API for the configured MinIP detector."""

    def __init__(
        self,
        weights: str | Path | None = None,
        *,
        config: PipelineConfig | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config or PipelineConfig.preset("portable-torch")
        self.backend = self.config.detection.backend
        self.weights = resolve_asset_path(weights or self.config.models.paths()[self.backend])
        self.device = self._normalize_device(device or self.config.runtime.yolo_device)
        self._model: Any | None = None

    @staticmethod
    def _normalize_device(device: str) -> str:
        if device == "auto":
            import torch

            return "0" if torch.cuda.is_available() else "cpu"
        return device.split(":", 1)[1] if device.startswith("cuda:") else device

    @property
    def model(self) -> Any:
        if self._model is None:
            if not self.weights.is_file():
                raise FileNotFoundError(f"{self.backend} weights do not exist: {self.weights}")
            if self.backend == "rfdetr":
                self._model = load_rfdetr(self.weights, self.device)
            elif self.backend == "center":
                from holod3.center_backend import CenterBackend

                self._model = CenterBackend(self.weights, self.device)
            else:
                try:
                    from ultralytics import YOLO
                except ModuleNotFoundError as exc:
                    if exc.name != "ultralytics":
                        raise
                    raise RuntimeError("YOLO requires the yolo extra. Run uv sync --extra yolo.") from exc
                self._model = YOLO(str(self.weights))
        return self._model

    @staticmethod
    def read_image(path: str | Path) -> np.ndarray:
        resolved = Path(path).expanduser().resolve()
        image = cv2.imread(str(resolved), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError(f"Could not read image: {resolved}")
        return image

    def predict_prepared_batch(
        self,
        images: list[np.ndarray],
        *,
        confidence: float,
        nms_iou: float,
        image_size: int,
        max_detections: int,
        half: bool = False,
        yolo_predictor: type | None = None,
    ) -> list[DetectionArrays]:
        """Run contrast-mapped grayscale triplets. Center also accepts 2D grayscale arrays."""
        if self.backend == "center":
            if half:
                raise ValueError("The center detector selects precision from the checkpoint. Omit --half.")
            if nms_iou != 1.0:
                raise ValueError("The center detector uses local peak suppression. Omit the IoU override.")
            results = self.model.predict(
                images, image_size=image_size, confidence=confidence, max_detections=max_detections
            )
            frames = []
            for result in results:
                xywh = result[:, :4]
                xy, half_size = xywh[:, :2], xywh[:, 2:] / 2
                boxes = np.column_stack((xy - half_size, xy + half_size))
                frames.append(DetectionArrays(boxes, xywh, result[:, 4], np.zeros(len(result), dtype=np.int64)))
            return frames
        if self.backend == "rfdetr":
            if half:
                raise ValueError("The RF-DETR particle detector uses FP32. Omit --half.")
            results = self.model.predict(
                images, threshold=confidence, shape=(image_size, image_size), include_source_image=False
            )
            # RF-DETR unwraps a batch of one, including the last partial batch.
            if not isinstance(results, list):
                results = [results]
            frames = []
            for result in results:
                boxes, scores, classes = particle_boxes(
                    result, confidence=confidence, iou=nms_iou, max_detections=max_detections
                )
                xywh = np.column_stack(((boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]))
                frames.append(DetectionArrays(boxes, xywh, scores, classes))
            return frames

        results = self.model.predict(
            source=images,
            imgsz=image_size,
            conf=confidence,
            iou=nms_iou,
            device=self.device,
            max_det=max_detections,
            verbose=False,
            save=False,
            stream=False,
            end2end=False,
            **({"predictor": yolo_predictor} if yolo_predictor is not None else {}),
            **({"half": True} if half else {}),
        )
        frames = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                frames.append(DetectionArrays(np.empty((0, 4)), np.empty((0, 4)), np.empty(0), np.empty(0, int)))
            else:
                # Preserve Ultralytics' own FP32 center calculation for downstream ROI measurements.
                frames.append(
                    DetectionArrays(
                        boxes.xyxy.detach().cpu().numpy(),
                        boxes.xywh.detach().cpu().numpy(),
                        boxes.conf.detach().cpu().numpy(),
                        boxes.cls.detach().cpu().numpy().astype(np.int64),
                    )
                )
        return frames

    def predict(
        self,
        image: str | Path | np.ndarray,
        *,
        confidence: float | None = None,
        nms_iou: float | None = None,
        max_detections: int | None = None,
        image_size: int | None = None,
    ) -> list[Detection]:
        raw = self.read_image(image) if isinstance(image, (str, Path)) else image
        height, width = raw.shape[:2]
        detection = self.config.detection
        prepared = prepare_minip(raw, input_max=detection.contrast_input_max, single_channel=self.backend == "center")
        (result,) = self.predict_prepared_batch(
            [prepared],
            image_size=image_size or detection.image_size,
            confidence=detection.confidence if confidence is None else confidence,
            nms_iou=detection.nms_iou if nms_iou is None else nms_iou,
            max_detections=max_detections or detection.max_detections,
        )
        return [
            Detection(
                class_id=int(class_id),
                confidence=float(score),
                x1=float(coords[0]),
                y1=float(coords[1]),
                x2=float(coords[2]),
                y2=float(coords[3]),
                image_width=int(width),
                image_height=int(height),
            )
            for coords, score, class_id in zip(result.xyxy, result.scores, result.classes, strict=True)
        ]

    def predict_directory(
        self,
        image_dir: str | Path,
        *,
        limit: int | None = None,
    ) -> pd.DataFrame:
        directory = Path(image_dir).expanduser().resolve()
        extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        paths = sorted(
            (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in extensions),
            key=_natural_key,
        )
        if limit is not None and limit > 0:
            paths = paths[:limit]
        rows: list[dict[str, Any]] = []
        for frame, path in enumerate(paths):
            for index, detection in enumerate(self.predict(path)):
                rows.append({"frame": frame, "file": path.name, "detection_id": index, **detection.to_dict()})
        table = pd.DataFrame(
            rows,
            columns=[
                "frame",
                "file",
                "detection_id",
                "class_id",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2",
                "image_width",
                "image_height",
                "center_x",
                "center_y",
                "width",
                "height",
            ],
        )
        table.attrs["image_count"] = len(paths)
        return table

    def annotate(
        self,
        image: str | Path | np.ndarray,
        detections: Iterable[Detection] | None = None,
    ) -> np.ndarray:
        raw = self.read_image(image) if isinstance(image, (str, Path)) else image
        output = prepare_minip(raw, input_max=self.config.detection.contrast_input_max)
        selected = list(detections) if detections is not None else self.predict(raw)
        for detection in selected:
            start = (int(round(detection.x1)), int(round(detection.y1)))
            end = (int(round(detection.x2)), int(round(detection.y2)))
            cv2.rectangle(output, start, end, (31, 211, 255), 2, cv2.LINE_AA)
            label = f"particle {detection.confidence:.2f}"
            cv2.putText(
                output,
                label,
                (start[0], max(14, start[1] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (31, 211, 255),
                1,
                cv2.LINE_AA,
            )
        return output
