"""Associate particles in 2D only, independently for each image and distance gate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.evaluate_pipeline import match_frame

GATES = (0.5, 1, 2, 4, 8)


def associate(truth, predictions, gate):
    """Rows are [x, y, absolute depth, diameter]. -1 denotes an unmatched prediction."""
    labels = np.full(len(predictions), -1, dtype=int)
    ground = pd.DataFrame(truth[:, :2], columns=["x_px", "y_px"])
    detected = pd.DataFrame(predictions[:, :2], columns=["xc", "yc"])
    for i, j, _ in match_frame(ground, detected, gate):
        labels[j] = i
    return labels


def errors(truth, predictions, labels):
    matched = labels >= 0
    delta = predictions[matched, :4] - truth[labels[matched], :4]
    return np.column_stack((np.linalg.norm(delta[:, :2], axis=1), delta[:, 2:]))


def summarize(n, m, delta):
    k = len(delta)
    result = dict(
        truth=n,
        predictions=m,
        tp=k,
        fp=m - k,
        fn=n - k,
        recall=k / n if n else None,
        precision=k / m if m else None,
        f1=2 * k / (m + n) if m + n else None,
    )
    for i, name in enumerate(("xy_px", "depth_um", "diameter_um")):
        err = delta[:, i]
        ae = np.abs(err)
        for key, func in (
            ("mae", np.mean),
            ("median_ae", np.median),
            ("p90_ae", lambda v: np.quantile(v, 0.9)),
            ("p95_ae", lambda v: np.quantile(v, 0.95)),
        ):
            result[f"{name}_{key}"] = float(func(ae)) if k else None
        result[f"{name}_rmse"] = float(np.sqrt((err**2).mean())) if k else None
        if i:
            result[f"{name}_bias"] = float(err.mean()) if k else None
    return result
