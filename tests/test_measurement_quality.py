"""Synthetic, optional warning scores must leave the full measurement table intact."""

import json

import numpy as np
import pandas as pd
import pytest

from holod3.artifacts import sha256_file
from scripts.score_measurement_quality import main as score
from src.detection.measurement_quality import (
    COLUMNS,
    DEPTH,
    EVENT,
    FORMAT,
    KEYS,
    PARENTS,
    TREES,
    MeasurementQuality,
    features,
    load_run,
)

HASHES = {name: f"{index:064d}" for index, name in enumerate(PARENTS)}


def example(root):
    results = pd.DataFrame(dict(
        frame=[0, 1, 0, 1], file=["a.png", "b.png", "a.png", "b.png"], row_id=[14, 15, 32, 33],
        xc=[45., 90., 130., 180.], yc=154., seg_xc=90., seg_yc=154., phase_x_px=90.1, phase_y_px=154.,
        img_w=1024, img_h=1024, phase_mask_softness=0.1, diameter_um=96., slice_diam_pred_um=99.,
        slice_diam_sigma_um=1., w=12., h=10., conf=0.7, z_um=3000., coarse_slice=33, axial_correction_um=20.,
        depth_candidate_rank=2, rank_before_comparison=1, depth_quality_score=0.53, focus_comparison_margin=1.2,
        bbox_avg_side_um=110., diameter_method="area", diameter_fallback_to_contrast_area=0,
        model_score=3., coarse_score=2., final_diameter_um=99., rim_diameter_um=[99., 100., 98., 101.],
        rim_applied=[False, True, True, True], rim_z_um=[3000., 3100., 2900., 3000.],
    ))
    for name, value in HASHES.items():
        results[name + "_checkpoint_sha256"] = value
    summary = dict(
        holography_mode="dual_phase_retrieval", depth_scorer="complex", depth_slice_step=16,
        optics=dict(pixel_pitch_um=10., slice_spacing_um=100., wavelength_um=0.6328, slice_count=1024, reconstruction_start_um=80200.),
        local_refinement=True, recenter_on_slice=False, diameter_calibration=None,
        performance_options=dict(complex_max_candidates=13, phase_centroids=True, fft_padding_side=1536,
                                 yolo_image_size=1024),
        fallbacks=dict(depth_router=False, minip_bbox=True, diameter_underprediction=True,
                       diameter_ratio_threshold=0.35, diameter_min_bbox_side_um=250.),
        selected_frames=3, model_artifacts={k: {"sha256": v} for k, v in HASHES.items()},
    )
    (root / "pipeline_summary.json").write_text(json.dumps(summary))
    results.to_csv(root / "particles_3d.csv", index=False)
    (root / "frame_stats.csv").write_text("frame,file,n_detections\n0,a.png,2\n1,b.png,2\n2,c.png,0\n")
    return results, summary


def checkpoint(root):
    width = 2**DEPTH
    leaves = np.zeros((TREES, width))
    leaves[0, width // 2:] = -1
    data = dict(
        format=FORMAT, columns=list(COLUMNS), event=EVENT, parents=HASHES, cutoff=.5, bias=0.,
        feature=np.full((TREES, width - 1), COLUMNS.index("rim_shift")).tolist(),
        threshold=np.zeros((TREES, width - 1)).tolist(), leaves=leaves.tolist(),
    )
    path = root / "model.json"
    path.write_text(json.dumps(data))
    return path, data


def test_quality_keeps_original_rows_and_strict_cutoff(tmp_path):
    rows, _ = example(tmp_path)
    path, _ = checkpoint(tmp_path)
    original = {f: sha256_file(f) for f in tmp_path.iterdir()}
    out = tmp_path / "review.csv"
    cmd = ["--run-dir", str(tmp_path), "--model", str(path), "--out", str(out)]
    score(cmd)
    q = pd.read_csv(out)
    pd.testing.assert_frame_equal(q[KEYS], rows[KEYS])
    assert q.review_recommended.tolist() == [False, True, False, False]
    np.testing.assert_allclose(q.measurement_quality, [.5, 1 / (1 + np.e), .5, .5])
    with pytest.raises(FileExistsError):
        score(cmd)
    assert all(sha256_file(f) == digest for f, digest in original.items())
    model = MeasurementQuality(path, HASHES)
    rev = rows.iloc[::-1].copy()
    rev["unrelated"] = True
    np.testing.assert_array_equal(features(rev), features(rows)[::-1])
    assert model.review(rows.iloc[:0]).empty
    with pytest.raises(ValueError, match="rim"):
        features(rows.assign(rim_diameter_um=np.nan))
    with pytest.raises(ValueError, match="boolean"):
        features(rows.assign(rim_applied="False"))


def test_quality_rejects_mixed_or_missing_results(tmp_path):
    rows, summary = example(tmp_path)
    for invalid in (rows.iloc[:3], rows.assign(row_id=0), rows.assign(file="x")):
        invalid.to_csv(tmp_path / "particles_3d.csv", index=False)
        with pytest.raises(ValueError, match="statistics"):
            load_run(tmp_path)
    rows.assign(detector_checkpoint_sha256="f" * 64).to_csv(tmp_path / "particles_3d.csv", index=False)
    with pytest.raises(ValueError, match="detector"):
        load_run(tmp_path)
    (tmp_path / "pipeline_summary.json").write_text(json.dumps(summary | {"depth_slice_step": 8}))
    with pytest.raises(ValueError, match="16-slice"):
        load_run(tmp_path)


def test_quality_checkpoint_identity_and_tree_schema(tmp_path):
    path, doc = checkpoint(tmp_path)
    with pytest.raises(ValueError, match="parent"):
        MeasurementQuality(path, HASHES | {"diameter": "f" * 64})
    for key, value in [
        ("format", "bad"), ("feature", [[0]]), ("threshold", True), ("columns", []),
        ("event", {}), ("bias", float("nan")), ("cutoff", -1), ("leaves", []),
    ]:
        path.write_text(json.dumps(doc | {key: value}))
        with pytest.raises(ValueError):
            MeasurementQuality(path, HASHES)
    doc["feature"][0][0] = len(COLUMNS)
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="index"):
        MeasurementQuality(path, HASHES)


def test_quality_training_and_export_match(tmp_path):
    pytest.importorskip("sklearn")
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    from scripts.train_measurement_quality import SETTINGS, fit, targets

    a, _ = example(tmp_path)
    truth = pd.DataFrame(dict(
        frame=[0, 1, 0, 1], x_px=[37., 90., 130., 190.], y_px=154.,
        z_um=[3800., 2301., 2900., 3000.], diameter_um=[94., 100., 104., 101.],
    ))
    good, matched = targets(a.set_index("row_id"), truth)
    assert good.tolist() == [True, True, False, False]
    assert matched.tolist() == [True, True, True, False]
    rng = np.random.default_rng(42)
    x = rng.normal(size=(970, len(COLUMNS))).astype(np.float32)
    y = (x[:, 1] + .5 * x[:, 3]) > 0
    m = np.arange(len(x)) % 3 != 0
    with threadpool_limits(limits=1):
        raw = fit([(x[:800], y[:800], m[:800])], [(x[800:], y[800:], m[800:])], HASHES)
        model = HistGradientBoostingClassifier(**SETTINGS).fit(x[:800], y[:800])
        expected = model.predict_proba(x)[:, 1]
    path = tmp_path / "learned.json"
    path.write_text(json.dumps(raw, allow_nan=False))
    scorer = MeasurementQuality(path, HASHES)
    np.testing.assert_allclose(scorer.score(x), expected, atol=1e-14, rtol=0)
    assert scorer.cutoff == pytest.approx(np.quantile(expected[800:][m[800:]], .01, method="lower"), abs=1e-14)


def test_empty_run_has_header_and_no_reviews(tmp_path):
    rows, _ = example(tmp_path)
    rows.iloc[:0].to_csv(tmp_path / "particles_3d.csv", index=False)
    stats = pd.read_csv(tmp_path / "frame_stats.csv")
    stats.assign(n_detections=0).to_csv(tmp_path / "frame_stats.csv", index=False)
    path, _ = checkpoint(tmp_path)
    out = tmp_path / "empty.csv"
    score(["--run-dir", str(tmp_path), "--model", str(path), "--out", str(out)])
    assert out.read_text().splitlines() == ["frame,file,row_id,measurement_quality,review_recommended"]


def test_measurement_quality_settings_and_invalid_inputs(tmp_path):
    rows, summary = example(tmp_path)
    loaded, parents = load_run(tmp_path)
    assert parents == HASHES and loaded["diameter_checkpoint_sha256"].eq(HASHES["diameter"]).all()
    invalid = rows.assign(slice_diam_sigma_um=-np.inf)
    with pytest.raises(ValueError, match="inputs"):
        features(invalid)
    with pytest.raises(ValueError, match="boolean"):
        features(rows.assign(rim_applied=1))
    with pytest.raises(ValueError, match="statistics"):
        rows.assign(row_id=[0.1, 1.1, 2.1, 3.1]).to_csv(tmp_path / "particles_3d.csv", index=False)
        load_run(tmp_path)
    rows.to_csv(tmp_path / "particles_3d.csv", index=False)
    for altered in [
        {"local_refinement": False},
        {"performance_options": summary["performance_options"] | {"complex_max_candidates": 8}},
        {"optics": summary["optics"] | {"reconstruction_start_um": 100}},
        {"fallbacks": summary["fallbacks"] | {"depth_router": True}},
    ]:
        (tmp_path / "pipeline_summary.json").write_text(json.dumps(summary | altered))
        with pytest.raises(ValueError, match="16-slice"):
            load_run(tmp_path)


def test_fit_checks_image_reuse_and_alignment(tmp_path, monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("sklearn")
    from scripts import train_measurement_quality as trainer

    rows, summary = example(tmp_path)
    config = tmp_path / "acquisition.yaml"
    config.write_text("test")
    summary["acquisition_config_sha256"] = sha256_file(config)
    (tmp_path / "pipeline_summary.json").write_text(json.dumps(summary))
    paths = [tmp_path / f"image-{i}" for i in range(6)]
    for path in paths:
        path.write_text(path.name)
    frames = [
        SimpleNamespace(stem=k, primary=paths[2 * j], secondary=paths[2 * j + 1], minip=None)
        for j, k in enumerate("abc")
    ]
    monkeypatch.setattr(trainer.AcquisitionConfig, "load", lambda path: SimpleNamespace(frame_records=lambda: frames))
    labels = pd.DataFrame(dict(frame=rows.frame, x_px=rows.xc, y_px=rows.yc,
                               diameter_um=rows.rim_diameter_um, z_um=rows.rim_z_um))
    monkeypatch.setattr(trainer, "load_truth", lambda path: labels)
    inputs = [(tmp_path, tmp_path)]
    samples, parents = trainer.load_samples(inputs)
    assert parents == HASHES and samples[0][1].all() and samples[0][2].all()
    with pytest.raises(ValueError, match="Repeated"):
        trainer.load_samples(inputs + inputs)
    frames[0].stem = "other"
    with pytest.raises(ValueError, match="frame names"):
        trainer.load_samples(inputs)
    config.write_text("wrong")
    with pytest.raises(ValueError, match="does not match"):
        trainer.load_samples(inputs)
