from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from holod3.rules import choose_final_diameter, should_use_depth_fallback
from holod3.visualization import write_particle_animation
from src.detection.depth_and_slice_fused import add_hybrid_columns


def test_depth_router_requires_both_fallback_measurement_and_small_diameter() -> None:
    assert should_use_depth_fallback("bbox_fallback_empty_roi", 75.0)
    assert not should_use_depth_fallback("contrast_area", 50.0)
    assert not should_use_depth_fallback("bbox_fallback", 75.1)
    assert not should_use_depth_fallback("bbox_fallback", 50.0, enabled=False)


def test_diameter_safety_rule_preserves_measured_pitch_when_available() -> None:
    decision = choose_final_diameter(
        slice_prediction_um=60.0,
        minip_diameter_um=200.0,
        diameter_px=20.0,
        bbox_width_px=30.0,
        bbox_height_px=30.0,
    )
    assert decision.bbox_average_side_um == 300.0
    assert decision.fallback_applied
    assert decision.final_diameter_um == 200.0
    assert decision.source == "contrast_area_fallback"


def test_physical_output_columns_use_acquisition_scales() -> None:
    frame = pd.DataFrame(
        [
            {
                "diameter_px": 10.0,
                "diameter_um": 80.0,
                "w": 20.0,
                "h": 20.0,
                "slice_diam_pred_um": 70.0,
                "seg_xc": 2.5,
                "seg_yc": 4.0,
                "slice": 3,
            }
        ]
    )
    output, count = add_hybrid_columns(
        frame,
        ratio_threshold=0.35,
        min_bbox_side_um=250.0,
        pixel_pitch_um=8.0,
        reconstruction_start_um=1200.0,
        slice_spacing_um=40.0,
    )
    assert count == 0
    assert output.loc[0, "x_um"] == 20.0
    assert output.loc[0, "y_um"] == 32.0
    assert output.loc[0, "z_um"] == 80.0
    assert output.loc[0, "depth_um"] == 1280.0


def test_animation_is_self_contained_and_labels_independent_frames(tmp_path: Path) -> None:
    csv_path = tmp_path / "particles_3d.csv"
    pd.DataFrame(
        [
            {"frame": 0, "x_um": 1.0, "y_um": 2.0, "depth_um": 3.0, "final_diameter_um": 40.0},
            {"frame": 1, "x_um": 2.0, "y_um": 3.0, "depth_um": 4.0, "final_diameter_um": 60.0},
        ]
    ).to_csv(csv_path, index=False)
    output = write_particle_animation(csv_path, tmp_path / "particles_3d.html")
    html = output.read_text(encoding="utf-8")
    assert "plotly.js" in html.lower()
    assert "Independent per-frame measurements" in html
    assert "Frame " in html and "Play" in html and "Pause" in html


def test_animation_rejects_empty_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "empty.csv"
    pd.DataFrame(columns=["x_um", "y_um", "depth_um", "final_diameter_um"]).to_csv(csv_path, index=False)
    try:
        write_particle_animation(csv_path, tmp_path / "output.html")
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("empty particle CSV should be rejected")


@pytest.mark.parametrize(
    ("available", "choice", "selected"),
    [
        ((), "auto", "base"),
        (("rim",), "auto", "rim"),
        (("frame",), "auto", "frame"),
        (("frame", "rim"), "auto", "base"),
        (("frame", "rim"), "rim", "rim"),
        (("frame", "rim"), "frame", "frame"),
        (("rim",), "base", "base"),
    ],
)
def test_viewer_keeps_estimate_pairs_and_original_frame_order(tmp_path, monkeypatch, available, choice, selected):
    import plotly.graph_objects as go

    data = pd.DataFrame({
        "frame": [3, 0, 3], "x_um": [2, 1, 4], "y_um": [2, 4, 5], "xc": [0, 0, 0],
        "z_um": [12, 13, 14], "depth_um": [112, 113, 114], "final_diameter_um": [47, 33, 58],
        "unused": ["a", "b", "c"],
    })
    for kind in available:
        offset = 1 if kind == "rim" else -2
        data[f"{kind}_z_um"] = data.z_um + offset
        data[f"{kind}_depth_um"] = data.depth_um + offset
        data[f"{kind}_diameter_um"] = data.final_diameter_um - offset
    src = tmp_path / "detections.csv"
    data.to_csv(src, index=False)
    before = src.read_bytes()
    figures = []
    monkeypatch.setattr(go.Figure, "write_html", lambda obj, *args, **kwargs: figures.append(obj))
    write_particle_animation(src, tmp_path / "view.html", estimates=choice)
    assert src.read_bytes() == before
    figure, = figures
    z = "depth_um" if selected == "base" else f"{selected}_depth_um"
    d = "final_diameter_um" if selected == "base" else f"{selected}_diameter_um"
    assert figure.layout.meta == {"estimates": selected, "depth_column": z, "diameter_column": d}
    assert [s.label for s in figure.layout.sliders[0].steps] == ["0", "3"]
    assert [f.name for f in figure.frames] == ["0", "3"]
    np.testing.assert_array_equal(figure.data[0].z, data.loc[data.frame == 0, z])
    low, high = np.percentile(data[d], [5, 95])
    for fr in figure.frames:
        trace, = fr.data
        group = data[data.frame == int(fr.name)]
        np.testing.assert_array_equal(trace.x, group.x_um)
        np.testing.assert_array_equal(trace.y, group.y_um)
        np.testing.assert_array_equal(trace.z, group[z])
        np.testing.assert_array_equal(trace.marker.color, group[d])
        np.testing.assert_array_equal(trace.customdata, group[d])
        np.testing.assert_allclose(trace.marker.size, 4 + 10 * np.clip((group[d] - low) / (high - low), 0, 1))
        assert (trace.marker.cmin, trace.marker.cmax) == (data[d].min(), data[d].max())
        assert z in trace.hovertemplate and d in trace.hovertemplate


def test_explicit_corrected_viewer_rejects_missing_and_invalid_pairs(tmp_path):
    src, out = tmp_path / "measurements.csv", tmp_path / "view.html"
    data = pd.DataFrame({"xc": [1], "yc": [2], "z_um": [3], "diameter_um": [4], "rim_z_um": [5]})
    data.to_csv(src, index=False)
    with pytest.raises(ValueError, match="rim_diameter_um"):
        write_particle_animation(src, out, estimates="rim")
    with pytest.raises(ValueError, match="frame_depth_um"):
        write_particle_animation(src, out, estimates="frame")
    with pytest.raises(ValueError, match="Unknown estimates"):
        write_particle_animation(src, out, estimates="other")
    data.assign(rim_diameter_um=np.inf).to_csv(src, index=False)
    with pytest.raises(ValueError, match="Non-finite"):
        write_particle_animation(src, out)
    assert not out.exists()


def test_viewer_cli_can_select_relative_correction_without_frame_column(tmp_path):
    from holod3.cli import main

    src, out = tmp_path / "measurements.csv", tmp_path / "view.html"
    pd.DataFrame({
        "xc": [1], "yc": [2], "depth_um": [10], "diameter_um": [3], "frame_z_um": [8],
        "frame_diameter_um": [4], "rim_z_um": [6], "rim_diameter_um": [7],
    }).to_csv(src, index=False)
    assert main(["visualize", str(src), "--output", str(out), "--estimates", "frame", "--cdn"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "frame_z_um" in text and "frame_diameter_um" in text
    assert "rim_diameter_um" not in text and "frame=0" in text
