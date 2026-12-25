"""Training and portable tree parity for the optional second focus comparison."""

import json

import numpy as np
import pandas as pd
import pytest

from src.depth.pair_geometry import COLUMNS, MEASUREMENTS, GeometryInputs, GeometryRanker

pytest.importorskip("scipy")
from scripts.prepare_focus_geometry import labelled, replay_centres  # noqa: E402


def sample(n):
    i = np.arange(n)
    winner = (i + 1) % 3
    x = np.zeros((n, 3, len(MEASUREMENTS)), dtype=np.float32)
    x[:, :, MEASUREMENTS.index("diameter")] = 120
    x[i, i % 3, 0] = 10
    coords = np.zeros((n, 2))
    data = GeometryInputs(x, winner, coords, coords, coords + 12, np.ones((n, 3, 2)))
    return data


def test_training_replays_first_pass_csv_without_modifying_measurements(tmp_path):
    rows = pd.DataFrame(dict(xc=[457.5838012695313, 0.0], yc=[182.15756225585932, 2.0]), index=[5, 10])
    obs = sample(1)
    rows.to_csv(tmp_path / "particles.csv", index=False)
    expected = pd.read_csv(tmp_path / "particles.csv").to_numpy()
    frame, replay = replay_centres(rows, np.array([0]), obs)
    assert frame.index.equals(rows.index)
    np.testing.assert_array_equal(replay.centre, expected[:1])
    np.testing.assert_array_equal(frame.to_numpy(), expected)
    np.testing.assert_array_equal(obs.centre, np.zeros((1, 2)))
    assert rows.loc[5, "yc"] == 182.15756225585932


def test_geometry_labels_are_joined_only_after_measuring_the_entire_frame():
    rows = pd.DataFrame(dict(xc=[0, 2, 20, 40], yc=0), index=[17, 21, 23, 26])
    truth = pd.DataFrame(dict(x_px=[0, 40, 20], y_px=0, z_um=[80, 60, 30]), index=[5, 8, 9])
    obs = sample(3)
    z = np.arange(9).reshape(3, 3)
    profile = labelled(rows, truth, np.array([1, 2, 3]), obs, z)
    assert profile["detection_index"].tolist() == [2, 3]
    assert profile["truth_um"].tolist() == [30, 60]
    np.testing.assert_array_equal(profile["winner"], obs.winner[1:])
    for j, rev in enumerate((False, True)):
        np.testing.assert_array_equal(profile["features"][:, j], obs.matrix(rev).reshape(3, 2, -1)[1:])
    assert labelled(rows, truth, np.array([1]), sample(1), z[:1]) is None
    with pytest.raises(ValueError, match="indices"):
        labelled(rows, truth, np.array([2, 2, 3]), obs, z)


@pytest.mark.parametrize("overlap", [False, True])
def test_geometry_training_and_export_reproduce_both_directions(tmp_path, overlap):
    pytest.importorskip("sklearn")
    from threadpoolctl import threadpool_limits

    from scripts.train_focus_geometry import export, fit, load_examples, validate
    from src.depth.pair_geometry import OVERLAP_COLUMNS
    from src.depth.pairwise import GEOMETRY_FORMAT, OVERLAP_FORMAT

    columns = OVERLAP_COLUMNS if overlap else COLUMNS
    n = 180
    rows = pd.DataFrame(dict(xc=np.arange(n) * 12, yc=0))
    truth = pd.DataFrame(dict(x_px=rows.xc, y_px=0, z_um=2000.0))
    z = np.full((n, 3), 4500.0)
    indices = np.arange(n)
    obs = sample(n)
    chosen = np.where(indices % 2, obs.winner, indices % 3)
    z[indices, chosen] = 2800.0
    obs.values[:, :, 0] = 0
    obs.values[indices, chosen, 0] = 10
    if overlap:
        obs.masks = np.random.default_rng(923).random((n, 3, 16, 16), dtype=np.float32)
    profile = labelled(rows, truth, indices, obs, z, overlap=overlap)
    file = tmp_path / "profile.npz"
    np.savez(file, **profile, columns=columns)
    data = load_examples([(file, n)], overlap=overlap)
    with pytest.raises(ValueError, match="feature order"):
        load_examples([(file, n)], overlap=not overlap)
    assert data.matched == n and len(data.forward) == 270 and data.challenger_wins.sum() == 90
    assert np.array_equal(data.forward[:, 0], -data.reverse[:, 0])
    path = tmp_path / "parent.json"
    path.write_text(json.dumps({"format": "phase_pair_v1"}))
    with threadpool_limits(limits=2):
        estimator = fit(data)
        model = export(estimator, path, overlap=overlap)
        assert model["format"] == (OVERLAP_FORMAT if overlap else GEOMETRY_FORMAT)
        assert model["policy"]["margin"] == (2 if overlap else 1)
        with pytest.raises(ValueError, match="columns"):
            export(estimator, path, overlap=not overlap)
        assert model["comparison"] == json.loads(path.read_text())
        trees = GeometryRanker(json.loads(json.dumps(model["geometry"])), overlap=overlap)
        assert validate(data, estimator, trees)["correct_sign"] == 270
    np.savez(file, **profile, columns=columns[::-1])
    with pytest.raises(ValueError, match="feature order"):
        load_examples([(file, n)], overlap=overlap)
    profile["winner"][3] = -1
    np.savez(file, **profile, columns=columns)
    with pytest.raises(ValueError, match="profile"):
        load_examples([(file, n)], overlap=overlap)


def test_geometry_training_rejects_reused_frames_and_wrong_comparison(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    from types import SimpleNamespace

    from holod3.artifacts import sha256_file
    from scripts import train_focus_geometry as training
    from scripts.train_phase_diameter import read_phase_sources

    path = tmp_path / "parent.json"
    path.write_text("{}")
    manifest = tmp_path / "manifest.csv"
    profile = tmp_path / "capture"
    profile.write_text("test")
    row = dict(
        frame=0, split="train", primary_sha256="a"*64, secondary_sha256="b"*64,
        profile=profile.name, profile_sha256=sha256_file(profile), rows=1, detections=1, eligible=1,
        depth_sha256="d"*64, axial_sha256="e"*64, slice_step=16, max_candidates=13, fused_radial_reductions=1,
        comparison_sha256=sha256_file(path), centre_mode="direct",
    )
    profile2 = tmp_path / "other"
    profile2.write_text("holdout")
    valid = dict(row, frame=1, split="valid", primary_sha256="c"*64, profile=profile2.name,
                 profile_sha256=sha256_file(profile2))
    monkeypatch.setattr(training, "PairRanker", lambda *args, **kw: SimpleNamespace(geometry=None))
    monkeypatch.setattr(training, "verify_sources", lambda paths, exclude, parents: read_phase_sources(paths, exclude)[0])
    parents = path, path, path
    pd.DataFrame([row, valid]).to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="reused phase"):
        training.sources([manifest], [], parents, path)
    valid["secondary_sha256"] = "f"*64
    pd.DataFrame([row, valid]).to_csv(manifest, index=False)
    assert set(training.sources([manifest], [], parents, path)) == {"train", "valid"}
    pd.DataFrame([row, dict(valid, centre_mode="particle_csv")]).to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="detector centre"):
        training.sources([manifest], [], parents, path)
    path.write_text("changed")
    with pytest.raises(ValueError, match="first comparison"):
        training.sources([manifest], [], parents, path)
