"""Shared NumPy measurements for reference-frame correction and advisory scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

MAX_Z_UM = 102300.0
FEATURES = (
    "log_d", "diameter", "inv_d", "log_sigma", "sd_rel", "soft", "softness_d", "uncertainty",
    "phase_det", "phase_seg", "centre", "close_sensor", "edge_area", "clip_distance",
    "area_log", "box_log", "area_diff", "box_diff", "det_conf", "ratio", "quality", "score", "radial",
    "depth", "znear", "zfar", "displacement", "abs_displacement", "axial", "axial_abs", "rank",
    "changed", "margin", "fallback", "area_used",
    *(f"{name}{step}" for step in (1, 2, 4, 8) for name in ("c_sum", "c_prod", "r_sin", "r_cos")),
    *(f"z_{name}{step}" for step in (100, 1600) for name in ("sin", "cos")),
)


def features(rows: pd.DataFrame) -> np.ndarray:
    """Use only measured quantities available after the ordinary diameter fallback."""

    def val(name: str) -> np.ndarray:
        return rows[name].to_numpy(dtype=np.float64)

    d = val("slice_diam_pred_um").clip(1.0)
    sigma = val("slice_diam_sigma_um").clip(0.1)
    z = val("z_um")
    soft = val("phase_mask_softness")
    px, py = val("phase_x_px"), val("phase_y_px")
    ax, ay = val("seg_xc"), val("seg_yc")
    # Pixel centres in the 64 px crop that produced the phase mask.
    u = px - np.rint(ax - 32) + 0.5
    v = py - np.rint(ay - 32) + 0.5
    origin = np.hypot(u - 32, v - 32)
    axial = val("axial_correction_um")
    offset = z - (val("coarse_slice") - 1) * 100
    edge = np.minimum.reduce((px, py, val("img_w") - px, val("img_h") - py))
    box = val("bbox_avg_side_um").clip(1.0)
    area = val("diameter_um").clip(1.0)
    q = val("depth_quality_score").clip(1e-6, 1 - 1e-6)
    rank = val("depth_candidate_rank")
    if (rank < 1).any() or (z < 0).any() or (z > MAX_Z_UM).any():
        raise ValueError("Invalid depth or peak rank for frame correction")
    data = dict(
        log_d=np.log(d), diameter=d, inv_d=1.0 / d, log_sigma=np.log(sigma), sd_rel=np.log(sigma / d),
        soft=soft, softness_d=d * soft, uncertainty=sigma, phase_det=np.hypot(px - val("xc"), py - val("yc")),
        phase_seg=np.hypot(px - ax, py - ay), centre=origin, close_sensor=np.minimum(edge, 96),
        edge_area=np.clip(edge - d / 20, -16, 32), clip_distance=32 - origin - d / 20,
        area_log=np.log(area / d), box_log=np.log(box / d), area_diff=(area - d).clip(-50, 50),
        box_diff=(box - d).clip(-50, 50), det_conf=val("conf"), ratio=np.log(val("w").clip(0.1) / val("h").clip(0.1)),
        quality=np.log(q / (1 - q)), score=val("model_score"), radial=val("coarse_score"), depth=z,
        znear=np.minimum(z, 2400), zfar=np.minimum(MAX_Z_UM - z, 2400), displacement=offset,
        abs_displacement=abs(offset), axial=axial, axial_abs=abs(axial), rank=np.log(rank),
        changed=(val("rank_before_comparison") != rank).astype(float), margin=val("focus_comparison_margin"),
        fallback=val("diameter_fallback_to_contrast_area"),
        area_used=rows["diameter_method"].str.contains("fallback").to_numpy(dtype=float),
    )
    # Square-grid features are invariant to exchanging or reflecting crop axes.
    for step in (1, 2, 4, 8):
        angle = 2 * np.pi / step
        cx, cy = np.cos(u * angle), np.cos(v * angle)
        data[f"c_sum{step}"] = cx + cy
        data[f"c_prod{step}"] = cx * cy
        data[f"r_sin{step}"] = np.sin(d * angle / 20)
        data[f"r_cos{step}"] = np.cos(d * angle / 20)
    for step in (100, 1600):
        data[f"z_sin{step}"] = np.sin(2 * np.pi * z / step)
        data[f"z_cos{step}"] = np.cos(2 * np.pi * z / step)
    x = np.column_stack([data[key] for key in FEATURES]).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Expected finite frame correction measurements")
    return x
