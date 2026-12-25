"""Frame supervision, manifest identity, model selection and export tests."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from holod3.artifacts import sha256_file
from src.detection.frame_correction import FEATURES, FrameCorrection


def training_run(root):
    import cv2
    import yaml

    from src.depth.pairwise import PAIR_FORMAT

    for i, camera in enumerate(("a", "b")):
        (root / camera).mkdir()
        for frame in range(2):
            image = np.full((1024, 1024), 60 + 2 * i + frame, dtype=np.uint8)
            assert cv2.imwrite(str(root / camera / f"{frame}.png"), image)
    cfg = dict(
        schema_version=1, name="frame-example", description="", mode="dual_phase_retrieval",
        frames=dict(primary_holograms="a", secondary_holograms="b", minip=None),
        optics=dict(
            wavelength_um=0.6328, pixel_pitch_um=10., image_size_px=1024, reconstruction_start_um=80200.,
            slice_spacing_um=100., slice_count=1024, phase_retrieval_distance_um=33050.,
        ),
        reconstruction=dict(phase_retrieval_iterations=3, fft_padding_side=1536, minip_slice_step=2),
        calibration=dict(secondary_distortion_coefficients=None),
        transforms=dict(primary=[], secondary=[], minip=[]),
    )
    (root / "acquisition.yaml").write_text(yaml.safe_dump(cfg))
    labels = root / "truth"
    labels.mkdir()
    pd.DataFrame(dict(
        frame=[0, 0, 1, 1], particle_id=[1, 2, 1, 2], x_px=[82, 120, 82, 120], y_px=101,
        z_um=3025., diameter_um=99.,
    )).to_csv(labels / "particles.csv", index=False)
    pd.DataFrame(dict(
        frame=[0, 0, 1, 1], particle_id=[1, 2, 1, 2], bbox_x0=[77, 115, 77, 115], bbox_x1=[87, 125, 87, 125],
        bbox_y0=96, bbox_y1=106, bbox_w=10, bbox_h=10,
    )).to_csv(labels / "xy_rois.csv", index=False)
    pair = root / "pair.json"
    pair.write_text(json.dumps(dict(format=PAIR_FORMAT, parents=["1" * 64, "2" * 64, "3" * 64])))
    q = pd.DataFrame(dict(
        xc=[82., 120., 300.], yc=101., seg_xc=[82., 120., 300.], seg_yc=101., img_w=1024, img_h=1024,
        phase_x_px=[82., 120., 300.], phase_y_px=101., phase_mask_softness=0.1, diameter_um=96.,
        slice_diam_pred_um=98., slice_diam_sigma_um=1.2, w=12., h=10., conf=0.7,
        z_um=3000., coarse_slice=33, axial_correction_um=20., depth_method="radial_complex_pair_axial",
        depth_candidate_rank=2, rank_before_comparison=1, depth_quality_score=0.53, focus_comparison_margin=1.2,
        bbox_avg_side_um=110., diameter_method="area", diameter_fallback_to_contrast_area=[0, 1, 0],
        model_score=3., coarse_score=2., final_diameter_um=[98., 96., 98.],
    ))
    frames = pd.concat([q.assign(frame=i, file=f"{i}.png") for i in range(2)], ignore_index=True)
    frames["row_id"] = np.arange(len(frames))
    frames.to_csv(root / "particles_3d.csv", index=False)
    (root / "frame_stats.csv").write_text("frame,file,n_detections\n0,0.png,3\n1,1.png,3\n")
    (root / "splits.csv").write_text("frame,split\n0,train\n1,valid\n")
    meta = dict(
        phase_centroids=True, slice_start=1, slice_end=1024, slice_step=16, complex_max_candidates=13,
        processed_rows=6, axial_correction_sha256="2" * 64, focus_comparison_sha256=sha256_file(pair),
        fused_radial_reductions=False,
    )
    (root / "fused_depth_slice_metrics.json").write_text(json.dumps(meta))
    return pair


def test_frame_training_all_detections_separate_supervision_and_export(tmp_path):
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from argparse import Namespace

    from scripts import train_frame_correction as training
    from scripts.prepare_frame_correction import prepare

    pair = training_run(tmp_path)
    dest = tmp_path / "tables"
    args = Namespace(
        dataset=tmp_path, splits=tmp_path / "splits.csv", run_dir=tmp_path, focus_comparison=pair,
        frame_stats=None, output=dest,
    )
    prepare(args)
    manifest = dest / "manifest.csv"
    parts, groups = training.sources([manifest], [], pair)
    assert groups == [3]
    data = training.load_frames(parts["train"])
    assert data.counts.tolist() == [3]
    batch = training.Batch(data, torch.device("cpu"))
    assert batch.valid.sum().item() == 3
    assert batch.supervised[0, :3].tolist() == [[1, 1], [1, 0], [0, 0]]
    assert batch.target[0, 0].tolist() == [25., 1.]
    with pytest.raises(ValueError, match="reused phase source"):
        training.sources([manifest], [manifest], pair)
    fit = tmp_path / "fit"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        training.train(Namespace(
            manifests=[manifest], exclude_manifests=[], focus_comparison=pair, steps=8, eval_every=4, batch=1,
            lr=0.0014, seed=832193, device="cpu", output=fit,
        ))
    finally:
        torch.set_num_threads(threads)
    report = json.loads((fit / "report.json").read_text())
    assert report["checkpoint_sha256"] == sha256_file(fit / "best.pt")
    assert report["train_rows"] == 3 and report["valid_frames"] == 1
    assert all(report["selected"][key]["change_um"] < 0 for key in ("depth", "diameter"))
    correction = FrameCorrection(fit / "best.pt", pair)
    rows = pd.read_csv(tmp_path / "particles_3d.csv")
    correction.append(rows, 80200.)
    assert rows.loc[1, "frame_diameter_um"] == rows.loc[1, "final_diameter_um"]
    profile = parts["train"][0][0]
    with np.load(profile, allow_pickle=False) as a:
        altered = dict(a)
    altered["truth"][0, 0] = np.nan
    np.savez(profile, **altered)
    with pytest.raises(ValueError, match="measurements or labels"):
        training.load_frames(parts["train"])
    with pytest.raises(ValueError, match="modified profile"):
        training.sources([manifest], [], pair)


def test_frame_training_rejects_partial_frames_and_wrong_parent(tmp_path):
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from scripts.prepare_frame_correction import measurements

    pair = training_run(tmp_path)
    counts = tmp_path / "frame_stats.csv"
    counts.write_text("frame,file,n_detections\n0,0.png,2\n1,1.png,3\n")
    with pytest.raises(ValueError, match="complete set"):
        measurements(tmp_path, pair, counts)
    pair.write_text(pair.read_text() + "\n")
    with pytest.raises(ValueError, match="original focus comparison"):
        measurements(tmp_path, pair, counts)


def test_frame_selection_rejects_gain_that_hurts_another_manifest():
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from scripts.train_frame_correction import Frames, evaluate

    base = np.full((50, 2), 90.)
    frames = Frames(np.zeros((50, len(FEATURES))), base, base + 10., np.full(10, 5))
    delta = np.full_like(base, 8.)
    assert evaluate(frames, delta, [45, 5], 0)["eligible"]
    delta[-5:, 0] *= -1
    result = evaluate(frames, delta, [45, 5], 0)
    assert result["change_um"] < 0 and not result["eligible"]


def test_geometry_training_requires_the_exact_bundle_and_matching_reviews(tmp_path):
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    from scripts.prepare_frame_correction import measurements, parents
    from src.depth.pair_geometry import COLUMNS, POLICY, TREES
    from src.depth.pairwise import GEOMETRY_FORMAT

    pair = training_run(tmp_path)
    model = dict(kind="classifier", columns=list(COLUMNS), depth=5, bias=0, trees=[[[-1, 0, 0, 0, 0]]] * TREES)
    path = tmp_path / "bundle.json"
    obj = dict(format=GEOMETRY_FORMAT, policy=dict(POLICY), comparison=json.loads(pair.read_text()), geometry=model)
    path.write_text(json.dumps(obj))
    assert parents(path) == parents(pair)
    stats = tmp_path / "frame_stats.csv"
    with pytest.raises(ValueError, match="original focus"):
        measurements(tmp_path, path, stats)
    m = tmp_path / "fused_depth_slice_metrics.json"
    q = json.loads(m.read_text())
    q.update(focus_comparison_sha256=sha256_file(path), focus_geometry_reviews=2, focus_geometry_switches=1)
    m.write_text(json.dumps(q))
    with pytest.raises(ValueError, match="uncorrected"):
        measurements(tmp_path, path, stats)
    f = tmp_path / "particles_3d.csv"
    table = pd.read_csv(f)
    table["depth_method"] = "radial_complex_pair_geometry_axial"
    table["rank_before_geometry"] = [1, 2, 2, 2, 2, 2]
    table["focus_compared"] = True
    table["geometry_compared"] = [True, True, False, False, False, False]
    table["geometry_margin"] = [np.nextafter(1.0, 2.0), 1., 0., 0., 0., 0.]
    table.to_csv(f, index=False)
    _, signature = measurements(tmp_path, path, stats)
    assert signature["comparison_sha256"] == sha256_file(path)
    table.loc[0, "geometry_margin"] = 1.0
    table.to_csv(f, index=False)
    with pytest.raises(ValueError, match="geometry"):
        measurements(tmp_path, path, stats)
    obj["policy"]["min_diameter_um"] = 99
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="policy"):
        parents(path)
