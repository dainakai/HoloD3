"""Contracts for the optional comparison of two alternative foci."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from holod3.artifacts import sha256_file
from holod3.config import PipelineConfig, repository_root
from holod3.pipeline import HoloD3Pipeline
from src.depth.axial import AxialRefiner
from src.depth.pairwise import COLUMNS, FEATURES, N_TREES, PAIR_FORMAT, TREE_DEPTH, PairRanker
from src.detection.depth_and_slice_fused import parse_args
from src.detection.local_focus import LocalFocus
from src.detection.pair_focus import PairFocus, geometry, mask_statistics
from src.diam.model import PhaseAreaDiameterNet


def example(tmp_path):
    parents = {key: tmp_path / (key + ".pt") for key in ("depth", "axial", "diameter")}
    for key, p in parents.items():
        p.write_text(key)
    path = tmp_path / "pair.json"
    size = 2**TREE_DEPTH
    a = {
        "format": PAIR_FORMAT,
        "parents": [sha256_file(p) for p in parents.values()],
        "columns": list(COLUMNS),
        "policy": {"quality_gate": 6, "alternatives": 2, "margin": 0},
        "feature": [[0] * (size - 1) for _ in range(N_TREES)],
        "threshold": [[0.0] * (size - 1) for _ in range(N_TREES)],
        "leaves": [[-0.01] * (size // 2) + [0.01] * (size // 2) for _ in range(N_TREES)],
    }
    path.write_text(json.dumps(a))
    return path, parents, a


def test_pair_scores_and_reverse_direction(tmp_path):
    f, parents, _ = example(tmp_path)
    model = PairRanker(f, torch.device("cpu"), **parents)
    values = torch.zeros(2, 3, len(FEATURES))
    values[0, :, 0] = torch.tensor([1., 2., 0.])
    planes = torch.tensor([[17., 49., 81.], [1., 33., 65.]])
    attrs = torch.ones_like(planes)
    y = model.margins(values, planes, attrs)
    torch.testing.assert_close(y, torch.tensor([[0.96, -0.96], [0., 0.]], dtype=torch.float64))
    torch.testing.assert_close(model.margins(values[:0], planes[:0], attrs[:0]), y[:0])
    with pytest.raises(ValueError, match="two alternatives"):
        model.margins(values[:, :2], planes, attrs)
    values[0, 0, 1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model.margins(values, planes, attrs)


def test_pair_artifact_rejects_invalid_arrays_and_changed_parents(tmp_path):
    f, parents, a = example(tmp_path)
    for key, value in [
        ("feature", len(COLUMNS)), ("feature", -1), ("feature", 1.5),
        ("threshold", float("nan")), ("leaves", float("inf")), ("leaves", 101.0),
    ]:
        original = a[key][0][0]
        a[key][0][0] = value
        f.write_text(json.dumps(a))
        with pytest.raises(ValueError, match="comparison"):
            PairRanker(f, torch.device("cpu"), **parents)
        a[key][0][0] = original
    for change in ({"format": "other"}, {"policy": {}}, {"feature": []}, {"columns": list(reversed(COLUMNS))}):
        f.write_text(json.dumps(a | change))
        with pytest.raises(ValueError):
            PairRanker(f, torch.device("cpu"), **parents)
    f.write_text(json.dumps(a))
    for name, p in parents.items():
        p.write_text("other")
        with pytest.raises(ValueError, match="original"):
            PairRanker(f, torch.device("cpu"), **parents)
        p.write_text(name)


def detections(n):
    return pd.DataFrame(dict(
        diameter_um=100., diameter_px=10., w=12., h=10., conf=0.6, xc=35., yc=25., seg_xc=32., seg_yc=29.,
    ), index=np.arange(n))


def test_mask_shape_empty_and_symmetric():
    logits = torch.full((3, 16, 16), -1000.0)
    logits[1, 7:9, 7:9] = 1000
    logits[2, 7:9, 5:11] = 1000
    centre, spread, asymmetry, core = mask_statistics(logits)
    torch.testing.assert_close(centre[:, :2], torch.full((3, 2), 31.5))
    torch.testing.assert_close(centre[:, 2], torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(core, torch.tensor([0., 1., 1.]))
    assert torch.isfinite(spread).all() and asymmetry[2] > asymmetry[1] == 0
    rows = detections(2)
    rows.loc[1, "diameter_px"] = 0
    coords = geometry(rows, torch.device("cpu"))
    expected = torch.tensor([.6, 110., 5., 100., 35., 28., 32., 32.], dtype=torch.float64)
    torch.testing.assert_close(coords, expected.expand_as(coords))
    rows.loc[0, "conf"] = np.nan
    with pytest.raises(ValueError, match="geometry"):
        geometry(rows, torch.device("cpu"))


@torch.inference_mode()
def test_uncertain_only_skips_missing_planes_and_preserves_ties(tmp_path, monkeypatch):
    f, parents, _ = example(tmp_path)
    ranker = PairRanker(f, torch.device("cpu"), **parents)
    pair = PairFocus(ranker, AxialRefiner().eval(), PhaseAreaDiameterNet().eval(), 1.)
    calls = []

    def rescore(row, col):
        calls.append((row.tolist(), col.tolist()))
        return torch.tensor([[4., 0., 2., 0.]])

    n = 4
    engine = SimpleNamespace(
        local=SimpleNamespace(rows=torch.arange(n)), picked=torch.tensor([0, 0, 0, 2]),
        slices=torch.tensor([1, 33, 65, 97]), _rescore=rescore,
    )
    outputs = torch.full((n, 4, 4), -torch.inf)
    outputs[:, :3] = torch.zeros(3, 4)
    outputs[:, :3, 0] = torch.tensor([5., 3., 2.])
    outputs[1, 0, 2] = 6.
    outputs[3, 2, 0] = 6.
    scores = torch.ones(n, 4)
    scores[:, 3] = -torch.inf
    scores[0, 3] = 1
    scores[2, 2] = -torch.inf
    outputs[2, 2] = -torch.inf

    def fake_features(focus, row, col, raw, info):
        features = torch.zeros(len(row), len(FEATURES))
        features[:, 0] = torch.where(row == 0, col, 0).float()
        return features

    monkeypatch.setattr(pair, "features", fake_features)
    ids = torch.arange(4).expand(n, 4)
    selected = pair.choose(engine, ids, scores, outputs, detections(n))
    assert selected.tolist() == [3, 0, 0, 2]
    assert engine.picked.tolist() == [0, 0, 0, 2]
    assert pair.eligible.tolist() == [True, False, False, True]
    assert calls == [([0], [3])] and pair.evaluated == 6
    outputs[:, :, 2] = 8.
    assert torch.equal(pair.choose(engine, ids, scores, outputs, detections(n)), engine.picked)
    assert not pair.eligible.any() and not pair.margin.any() and pair.evaluated == 6


@torch.inference_mode()
def test_pair_features_include_quantized_field_and_signed_axial_size(tmp_path):
    f, parents, _ = example(tmp_path)
    pair = PairFocus(PairRanker(f, torch.device("cpu"), **parents), AxialRefiner().eval(), PhaseAreaDiameterNet().eval(), 1.)
    setup = SimpleNamespace(image_size=80, padding_side=256, slice_spacing_um=100, slice_transfer=torch.ones(1))
    local = LocalFocus(setup, 0.6328, 10., 9, retain_fields=False)
    local.begin_frame(torch.tensor([0, -12]), torch.tensor([0, -10]))
    patch = torch.randn(2, 96, 96, dtype=torch.complex64)
    engine = SimpleNamespace(
        local=local, slices=torch.tensor([1, 17]), scores=torch.ones(2, 2), first=1, last=17,
        _patch=lambda rows, columns: patch,
    )
    rows = torch.arange(2)
    x = pair.features(engine, rows, rows, torch.zeros(2, 4), geometry(detections(2), torch.device("cpu")))
    assert x.shape == (2, len(FEATURES)) and torch.isfinite(x).all()
    torch.testing.assert_close(x[:, FEATURES.index("abs_correction")], torch.zeros(2))
    torch.testing.assert_close(x[:, FEATURES.index("axial_box")], torch.full((2,), float(np.log(140/110))))


def test_pair_config_requires_cache_and_passes_file_to_both_commands(tmp_path):
    cfg = PipelineConfig.preset("radial-area").to_dict()
    r = cfg["reconstruction"]
    assert r["focus_comparison"] is None
    for invalid in ("", "  ", False):
        r.update(focus_comparison=invalid)
        with pytest.raises(ValueError, match="path or null"):
            PipelineConfig.from_mapping(cfg)
    r.update(focus_comparison=str(tmp_path / "pair.json"), depth_scorer="complex", slice_step=16, complex_max_candidates=13)
    with pytest.raises(ValueError, match="Focus comparison"):
        PipelineConfig.from_mapping(cfg)
    r.update(axial_correction=__file__)
    with pytest.raises(ValueError, match="Focus comparison"):
        PipelineConfig.from_mapping(cfg)
    cfg["runtime"].update(complex_field_cache_mib=1024, device="cpu", yolo_device="cpu")
    cfg["models"].update(yolo=__file__, depth_primary=__file__, diameter=__file__)
    pipeline = HoloD3Pipeline(PipelineConfig.from_mapping(cfg))
    kw = dict(acquisition=repository_root() / "data/demo/experimental/acquisition.yaml", run_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="Missing focus comparison"):
        pipeline.build_command(**kw)
    (tmp_path / "pair.json").touch()
    command = pipeline.build_command(**kw)
    assert command[command.index("--focus-comparison") + 1] == r["focus_comparison"]
    parsed = parse_args(["--acquisition-config", "demo.yaml", "--run-dir", "run", "--focus-comparison", r["focus_comparison"]])
    assert str(parsed.focus_comparison) == r["focus_comparison"]


def bundle(tmp_path, weight=0.015625):
    from src.depth.pair_geometry import COLUMNS as NAMES
    from src.depth.pair_geometry import POLICY, TREES
    from src.depth.pairwise import GEOMETRY_FORMAT

    path, parents, base = example(tmp_path)
    tree = [
        [NAMES.index("delta_diameter"), 0.0, 1, 2, 0.0],
        [-1, 0.0, 1, 1, -weight],
        [-1, 0.0, 2, 2, weight],
    ]
    model = {
        "kind": "classifier", "columns": list(NAMES), "depth": 5, "bias": 0.0,
        "trees": [tree for _ in range(TREES)],
    }
    obj = dict(format=GEOMETRY_FORMAT, comparison=base, policy=dict(POLICY), geometry=model)
    path.write_text(json.dumps(obj))
    return path, parents, obj


def test_geometry_checkpoint_validates_tree_structure_and_original_parents(tmp_path):
    import copy

    path, parents, obj = bundle(tmp_path)
    device = torch.device("cpu")
    assert PairRanker(path, device, **parents).geometry is not None
    for bad_node in (
        [], [1, 2], [149, 1, 1, 2, 0], [0, 0, -1, 2, 0], [0, 0, 1, 1, 0],
        [0, 0, 1, 0, 0], [0, np.nan, 1, 2, 0], [0, 0, 1.5, 2, 0], [-1, 0, 0, 0, 101],
    ):
        bad = copy.deepcopy(obj)
        bad["geometry"]["trees"][0][0] = bad_node
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="geometry"):
            PairRanker(path, device, **parents)
    for field, name, value in (
        ("geometry", "columns", []), ("geometry", "trees", []), ("geometry", "bias", 0.1),
        ("policy", "margin", 0), ("policy", "min_diameter_um", 80), ("comparison", "parents", []),
        ("comparison", "format", "unknown"), ("comparison", "columns", []),
    ):
        bad = copy.deepcopy(obj)
        bad[field][name] = value
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            PairRanker(path, device, **parents)


@pytest.mark.parametrize("weight,change", [(0.015625, True), (0.0078125, False)])
def test_geometry_gate_rival_order_and_strict_margin(tmp_path, weight, change):
    from src.depth.pair_geometry import DIAMETER, MEASUREMENTS, GeometryInputs

    path, parents, _ = bundle(tmp_path, weight)
    review = PairRanker(path, torch.device("cpu"), **parents).geometry
    data = np.zeros((5, 3, len(MEASUREMENTS)), dtype=np.float32)
    data[:, :, DIAMETER] = [[100, 230, 240], [170, 120, 90], [110, 130, 120], [110, 120, 140], [130, 130, 130]]
    pos = np.zeros((5, 2))
    prior = np.array([0, 1, 2, 0, 2])
    rows = GeometryInputs(data, prior, pos, pos, pos + 9, np.ones((5, 3, 2)))
    actual, active, margins = review.choose(rows)
    np.testing.assert_array_equal(active, [False, True, True, True, True])
    np.testing.assert_array_equal(margins, np.array([0, 1, 1, 1, 0]) * 128 * weight)
    np.testing.assert_array_equal(actual, [0, 0, 1, 1, 2] if change else prior)
    assert rows.matrix(False).shape == (10, 149)
    assert np.isfinite(rows.matrix(True)).all()
    data[0, 0, DIAMETER] = 101
    data[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        review.choose(rows)


@torch.inference_mode()
def test_geometry_uses_existing_masks_and_skips_ineligible(tmp_path, monkeypatch):
    from src.depth.pair_geometry import DIAMETER, GeometryBatch

    path, parents, _ = bundle(tmp_path)
    ranker = PairRanker(path, torch.device("cpu"), **parents)
    pair = PairFocus(ranker, AxialRefiner().eval(), PhaseAreaDiameterNet().eval(), 1.)
    n = 132
    ids = torch.tensor([2, 0, 1]).expand(n, 3)
    engine = SimpleNamespace(
        local=SimpleNamespace(rows=torch.arange(n)), picked=torch.zeros(n, dtype=torch.long),
        sizes=torch.ones(n, 3), slices=torch.tensor([1, 33, 65]),
    )
    calls = []

    def measured(focus, row, col, raw, info, *, details):
        calls.append(len(row))
        zeros = torch.zeros(len(row))
        details.append(GeometryBatch(zeros.double(), zeros, zeros, torch.zeros(len(row), 16, 16)))
        x = torch.zeros(len(row), len(FEATURES))
        x[:, DIAMETER] = torch.where(col == 1, 180, 115)
        x[row == 1, DIAMETER] = 95
        return x

    monkeypatch.setattr(pair, "features", measured)
    out = torch.zeros(n, 3, 4)
    out[:, :, 0] = torch.tensor([5., 4., 3.])
    out[0, 0, 2] = 6
    scores = torch.ones(n, 3)
    chosen = pair.choose(engine, ids, scores, out, detections(n))
    assert calls == [384, 9]
    assert chosen[:2].tolist() == [0, 0] and (chosen[2:] == 2).all()
    assert pair.review.previous_rank.tolist() == [1] * n
    assert pair.review.compared.tolist() == [False, False] + [True] * (n - 2)
    assert pair.review.margin.tolist() == [0., 0.] + [2.] * (n - 2)
    assert not pair.margin.any()
    out[:, :, 2] = 7
    assert torch.equal(pair.choose(engine, ids, scores, out, detections(n)), engine.picked)
    assert not pair.review.compared.any() and not pair.review.margin.any()
    assert calls == [384, 9]


@pytest.mark.parametrize("n", [0, 1, 27, 389])
def test_geometry_reversal_agrees_with_independent_measurements(n):
    from src.depth.pair_geometry import DIAMETER, MEASUREMENTS, GeometryInputs

    rng = np.random.default_rng(3047)
    points = rng.uniform(0, 1024, size=(n, 3, 2))
    points[::3, 1:] = points[::3, :1]  # Coincident foci also exercise the lower bound on separation.
    points[1::3, :, 0] = 23
    values = rng.normal(size=(n, 3, len(MEASUREMENTS))).astype(np.float32)
    values[:, :, DIAMETER] = rng.uniform(0, 500, size=(n, 3))
    values[::5, :, DIAMETER] = 100
    xy = points[:, 0]
    seg = xy + rng.uniform(-3, 3, size=(n, 2))
    seg[::4] = xy[::4]
    inputs = GeometryInputs(values, np.arange(n) % 3, xy, seg, rng.uniform(1, 60, size=(n, 2)), points)
    expected = np.concatenate([inputs.matrix(False), inputs.matrix(True)])
    np.testing.assert_array_equal(inputs.directions(), expected, strict=True)


def test_geometry_flat_gathers_match_scalar_tree_traversal():
    from src.depth.pair_geometry import COLUMNS, DEPTH, TREES, GeometryRanker

    rng = np.random.default_rng(17013)
    trees = []
    for k in range(TREES):
        split_count = 0 if k % 9 == 0 else 1 + k % DEPTH
        tree = []
        for j in range(split_count):
            col = int(rng.integers(len(COLUMNS)))
            cut = np.nextafter(float(np.float32(rng.normal())), np.inf).item()
            tree.append([col, cut, 2*j+1, 2*j+2, 0])
            tree.append([-1, 0, 2*j+1, 2*j+1, float(rng.normal())])
        tree.append([-1, 0, 2*split_count, 2*split_count, float(rng.normal())])
        trees.append(tree)
    ranker = GeometryRanker(dict(kind="classifier", columns=list(COLUMNS), depth=DEPTH, bias=0., trees=trees))
    x = rng.normal(size=(32, len(COLUMNS) * 2)).astype(np.float32)[:, ::2]
    col, cut = trees[1][0][:2]
    x[:3, col] = [cut, np.nextafter(np.float32(cut), np.float32(np.inf)), -1e-8]
    expected = []
    for row in x:
        total = 0.
        for tree in trees:
            node = tree[0]
            while node[0] != -1:
                node = tree[node[3] if float(row[node[0]]) > node[1] else node[2]]
            total += node[-1]
        expected.append(total)
    np.testing.assert_array_equal(ranker.scores(x), expected)
    assert ranker.scores(x[:0]).shape == (0,)
    x[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        ranker.scores(x)


def test_overlap_checkpoint_requires_extended_columns_and_masks(tmp_path):
    from src.depth.pair_geometry import DIAMETER, MEASUREMENTS, OVERLAP_COLUMNS, GeometryInputs
    from src.depth.pairwise import OVERLAP_FORMAT

    path, parents, obj = bundle(tmp_path)
    device = torch.device("cpu")
    obj["format"] = OVERLAP_FORMAT
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="policy"):
        PairRanker(path, device, **parents)
    obj["policy"]["margin"] = 2
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="feature order"):
        PairRanker(path, device, **parents)
    obj["geometry"]["columns"] = list(OVERLAP_COLUMNS)
    for tree in obj["geometry"]["trees"]:
        tree[0][:2] = [OVERLAP_COLUMNS.index("first_exposed_area"), 0.5]
    path.write_text(json.dumps(obj))
    model = PairRanker(path, device, **parents).geometry
    assert model.overlap and model.width == 204
    x = np.zeros((2, 3, len(MEASUREMENTS)), np.float32)
    x[:, :, DIAMETER] = 140
    x[1, 0, DIAMETER] = 100
    xy = np.full((2, 2), 31.5)
    data = GeometryInputs(x, np.zeros(2, dtype=np.int64), xy, xy, xy + 2, np.ones((2, 3, 2)))
    with pytest.raises(ValueError, match="phase masks"):
        model.choose(data)
    data.masks = np.zeros((2, 3, 16, 16), dtype=np.float32)
    data.masks[:, 2, 7, 7] = 1.0
    selected, active, margin = model.choose(data)
    np.testing.assert_array_equal(selected, [0, 0])
    np.testing.assert_array_equal(active, [True, False])
    np.testing.assert_array_equal(margin, [2., 0.])
    for tree in obj["geometry"]["trees"]:
        tree[1][4], tree[2][4] = -0.03125, 0.03125
    path.write_text(json.dumps(obj))
    model = PairRanker(path, device, **parents).geometry
    selected, active, margin = model.choose(data)
    np.testing.assert_array_equal(selected, [2, 0])
    np.testing.assert_array_equal(margin, [4., 0.])
    data.masks[0, 2, 7, 7] = np.nan
    with pytest.raises(ValueError, match="probabilities"):
        model.choose(data)
    obj["geometry"]["trees"][0][0][0] = 204
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="split"):
        PairRanker(path, device, **parents)


def test_overlap_columns_measure_partial_cells_and_both_directions():
    from src.depth.pair_geometry import COLUMNS as BASIC
    from src.depth.pair_geometry import DIAMETER, MEASUREMENTS, OVERLAP_COLUMNS, GeometryInputs

    rng = np.random.default_rng(501)
    n = 29
    x = rng.normal(size=(n, 3, len(MEASUREMENTS))).astype(np.float32)
    x[:, :, DIAMETER] = rng.uniform(20, 510, size=(n, 3))
    masks = rng.uniform(size=(n, 3, 16, 16)).astype(np.float32)
    seg = rng.uniform(-10, 1024, size=(n, 2))
    xy = seg + rng.normal(size=seg.shape)
    box = rng.uniform(0.2, 60, size=seg.shape)
    loc = xy[:, None, :] + rng.normal(size=(n, 3, 2))
    # The 4 x 4 detector straddles four cells equally. First mask and prior share only one cell.
    seg[0] = 32
    xy[0] = 31.5
    box[0] = 4
    masks[0] = 0
    masks[0, 0, 7, 7] = 1
    masks[0, 1, 7, 7:9] = 1
    masks[1] = 1
    masks[2] = 0
    data = GeometryInputs(x, np.arange(n) % 3, xy, seg, box, loc, masks)
    measured = data.directions(overlap=True)
    expected = np.concatenate([data.matrix(reverse, overlap=True) for reverse in [False, True]])
    assert measured.shape == (4 * n, len(OVERLAP_COLUMNS)) and np.isfinite(measured).all()
    np.testing.assert_array_equal(measured, expected)
    np.testing.assert_array_equal(measured[:, :len(BASIC)], data.directions())
    for column, value in [
        ("mask_shared", 1.), ("mask_jaccard", 0.5), ("mask_shared_in", 0.25),
        ("first_exposed_area", 1.), ("second_exposed_area", 0.), ("first_exposed_box_ex_share", 0.25),
    ]:
        assert measured[0, OVERLAP_COLUMNS.index(column)] == value
