from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.particles.generate import CASES, SEED, acquisition, sample, verify_data
from benchmarks.particles.holod3_runs import METHODS, cases_for
from benchmarks.particles.report import encode
from benchmarks.particles.rihvr import MINIMUMS, RECIPES, THRESHOLDS, read_blobs, select
from benchmarks.particles.score import GATES, associate, errors, summarize


@pytest.mark.parametrize("name", CASES)
def test_protocol_geometry_and_independent_seeds(name):
    config = CASES[name]
    i = list(CASES).index(name)

    def scene(frame):
        return sample(config, np.random.default_rng([SEED, i, frame]))

    objects = scene(1)
    np.testing.assert_array_equal(objects, scene(1))
    assert not np.array_equal(objects, scene(0))
    pitch = config["pitch"]
    diam = objects[:, 3]
    assert config["diameter"][0] <= diam.min() < diam.max() <= config["diameter"][1]
    assert np.all(objects[:, 2] >= config["start"])
    assert np.all(objects[:, 2] <= config["start"] + (config["planes"] - 1) * config["step"])
    sep = np.linalg.norm(objects[:, None, :2] - objects[None, :, :2], axis=2)
    np.fill_diagonal(sep, np.inf)
    assert np.all(sep >= 2 + (diam[:, None] + diam[None, :]) / (2 * pitch))
    single = acquisition(name, False)
    assert single["frames"] == {"primary_holograms": "primary", "minip": None}
    assert single["reconstruction"]["phase_retrieval_iterations"] == 0


def test_protocol_restricts_dual_and_phase_overlap_to_reference():
    for key, (_, _, preset, view) in METHODS.items():
        assert cases_for(key) == (["reference"] if preset.startswith("phase") or view == "dual" else list(CASES))
    dual = acquisition("reference", True)
    assert dual["frames"]["primary_holograms"] == acquisition("reference", False)["frames"]["primary_holograms"]
    assert dual["optics"]["phase_retrieval_distance_um"] == 33050


def test_maximum_cardinality_and_gate_specific_matching():
    pytest.importorskip("scipy")
    # Greedy nearest-first would take the 0.1 px edge, blocking a second match.
    truth = np.array([[0, 0, 10, 5], [1, 0, 300, 8]])
    pred = np.array([[0.1, 0, 310, 10, 10], [-0.6, 0, 8, 6, 6]])
    labels = associate(truth, pred, 1)
    assert labels.tolist() == [1, 0]
    assert associate(truth, pred, 0.5).tolist() == [0, -1]
    np.testing.assert_allclose(errors(truth, pred, labels), [[0.9, 10, 2], [0.6, -2, 1]])
    encoded, matched, _ = encode(truth, pred)
    assert encoded[0][-1] == [0, 1, 1, 1, 1]
    assert [len(v) for v in matched] == [1, 2, 2, 2, 2]


def test_boundary_included_and_duplicates_not_counted_twice():
    pytest.importorskip("scipy")
    truth = np.array([[0, 0, 10, 5]])
    pred = np.array([[0.5, 0, 220, 5], [0, 0.6, 10, 5]])
    labels = associate(truth, pred, 0.5)
    assert labels.tolist() == [0, -1]
    result = summarize(1, 2, errors(truth, pred, labels))
    assert result["recall"] == 1
    assert result["precision"] == 0.5
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["depth_um_mae"] == 210


def test_empty_frames_and_signed_errors():
    truth = np.array([[2, 3, 4, 5]])
    empty = np.empty((0, 4))
    for t, p in [(truth, empty), (empty, truth), (empty, empty)]:
        labels = associate(t, p, 4)
        result = summarize(len(t), len(p), errors(t, p, labels))
        assert result["depth_um_mae"] is None
        assert result["tp"] == 0 and (result["fn"], result["fp"]) == (len(t), len(p))
    stats = summarize(3, 2, np.array([[0.5, -3, 0], [1, 1, -2]]))
    assert stats["depth_um_bias"] == -1
    assert stats["depth_um_mae"] == 2
    assert stats["depth_um_rmse"] == pytest.approx(np.sqrt(5))
    assert stats["diameter_um_p95_ae"] == pytest.approx(1.9)


def test_rihvr_zero_based_depth_and_inclusive_bounds(tmp_path):
    file = tmp_path / "centroids.csv"
    file.write_text(
        "weighted x, weighted y, weighted z, # of voxels, xmin, xmax, ymin, ymax\n3.25, 2.5, 1.5, 14, 2, 5, 2, 2\n"
    )
    assert read_blobs(file, CASES["fine"]).tolist() == [[3.25, 2.5, 15075.0, 10.0, 14]]


def test_oracle_only_uses_calibration_and_selects_once_per_case(tmp_path):
    pytest.importorskip("scipy")
    d = tmp_path / "data/fine/calibration"
    d.mkdir(parents=True)
    (d / "truth.csv").write_text("frame,id,x_px,y_px,depth_um,diameter_um\n0,0,75,40,15150,25\n")
    for i in range(len(RECIPES)):
        trial = tmp_path / f"rihvr/fine/cal-{i}"
        trial.mkdir(parents=True)
        (trial / "timing.json").write_text("{}")
        for t in THRESHOLDS:
            z = 3 if i == 1 and t == 4 else 10
            (trial / f"seg-{t}.csv").write_text(
                "weighted x,weighted y,weighted z,# of voxels,xmin,xmax,ymin,ymax\n"
                f"75,40,{z},500,73,77,38,42\n10,10,10,9,10,10,10,10\n"
            )
    best = select(tmp_path, "fine")
    assert best["settings"] == RECIPES[1] and best["threshold"] == 4
    assert best["min_voxels"] == 20 and best["depth_um_mae"] == 0
    audit = json.loads((tmp_path / "rihvr/fine/oracle.json").read_text())
    assert len(audit["candidates"]) == len(RECIPES) * len(THRESHOLDS) * len(MINIMUMS)


def test_changed_data_is_rejected(tmp_path):
    from benchmarks.particles.generate import TEST_FRAMES, WAVE

    (tmp_path / "manifest.json").write_text(
        json.dumps(
            dict(seed=SEED, cases=CASES, test_frames=TEST_FRAMES, wavelength_um=WAVE, sha256={"beam.png": "1234"})
        )
    )
    (tmp_path / "beam.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Invalid dataset member"):
        verify_data(tmp_path)


def test_published_inputs_match_scored_files():
    assets = Path(__file__).resolve().parents[1] / "docs/benchmarks/particles"
    dataset = json.loads((assets / "protocol.json").read_text())["dataset"]
    with ZipFile(assets / "HoloD3-synthetic-v1.zip") as archive:
        assert json.loads(archive.read("data/manifest.json")) == dataset
        assert set(archive.namelist()) == {"data/manifest.json"} | {"data/" + path for path in dataset["sha256"]}
        for path, sha in dataset["sha256"].items():
            assert hashlib.sha256(archive.read("data/" + path)).hexdigest() == sha


def test_published_metrics_and_displayed_matches_agree():
    assets = Path(__file__).resolve().parents[1] / "docs/benchmarks/particles"
    js = (assets / "measurements.js").read_text()
    payload = json.loads(js.removeprefix("const BENCH = ").strip().removesuffix(";"))
    assert payload["gates"] == list(GATES)
    with (assets / "metrics.csv").open() as f:
        metrics = {(row["case"], row["method"], float(row["gate_px"])): row for row in csv.DictReader(f)}
    assert len(metrics) == (sum(len(cases_for(m)) for m in METHODS) + len(CASES)) * len(GATES)
    for name, c in payload["cases"].items():
        assert set(c["rows"]) == {m for m in METHODS if name in cases_for(m)} | {"rihvr"}
        for m, r in c["rows"].items():
            assert r["timing"]["seconds_per_frame"] > 0
            if m.startswith("pitch-") or m == "rihvr":
                # A historical what-if must never rescale a physical diameter twice.
                assert all(row[3] == row[4] for frame in r["frames"] for row in frame)
            for i, g in enumerate(GATES):
                deltas = []
                for truth, rows in zip(c["truth"], r["frames"], strict=True):
                    ids = np.array([row[5][i] if isinstance(row[5], list) else row[5] for row in rows], dtype=int)
                    used = ids[ids >= 0]
                    assert len(used) == len(set(used))
                    predictions = np.array([v[:4] for v in rows]).reshape(-1, 4)
                    diff = errors(np.asarray(truth), predictions, ids)
                    assert np.all(diff[:, 0] <= g + 2e-6)
                    deltas.append(diff)
                actual = summarize(sum(map(len, c["truth"])), sum(map(len, r["frames"])), np.vstack(deltas))
                for k, v in actual.items():
                    assert float(metrics[name, m, g][k]) == pytest.approx(v, abs=2e-6, rel=1e-8)


def test_rihvr_retains_zero_weight_component(tmp_path):
    file = tmp_path / "centroids.csv"
    file.write_text(
        "x (pixels),y (pixels),z (planes),weighted x,weighted y,weighted z,# of voxels,xmin,xmax,ymin,ymax\n"
        "20,16,50,nan,nan,nan,1,20,20,16,16\n"
    )
    fallback = []
    assert read_blobs(file, CASES["reference"], fallback_ids=fallback).tolist() == [[20, 16, 85200, 10, 1]]
    assert fallback == [0]


def test_optics_study_covers_its_declared_views_and_demo_truth():
    from benchmarks.particles.optics import EXTRA, PRESETS

    data = Path("docs/benchmarks/particles/optics.csv")
    with data.open() as f:
        records = list(csv.DictReader(f))
    expected = {
        (name, mode, method, gate)
        for name in (*EXTRA, *CASES)
        for mode in ("single", "dual")
        if mode == "single" or name in EXTRA or name == "reference"
        for method in PRESETS.values()
        for gate in GATES
    }
    assert len(records) == len(expected)
    for row in records:
        expected.remove((row["case"], row["mode"], row["preset"], float(row["gate_px"])))
        assert int(row["tp"]) + int(row["fn"]) == int(row["truth"])
        assert int(row["tp"]) + int(row["fp"]) == int(row["predictions"])
    scene = sample(EXTRA["green"], np.random.default_rng([SEED, 101, 1]))
    truth = np.loadtxt("data/demo/green/truth.csv", delimiter=",", skiprows=1)
    np.testing.assert_allclose(scene, truth[:, 2:])
