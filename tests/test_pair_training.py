"""Separation of labels, detector indices, training splits and the exported inference model."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from holod3.artifacts import sha256_file
from src.depth.pairwise import FEATURES, PairRanker

pytest.importorskip("scipy")
from scripts.prepare_focus_pairs import RecordingFocus, labelled  # noqa: E402


def test_match_whole_frame_before_selecting_eligible_rows():
    rows = pd.DataFrame(dict(xc=[0, 2, 20, 40], yc=[0] * 4), index=[13, 17, 18, 22])
    truth = pd.DataFrame(dict(
        x_px=[40, 0, 20], y_px=[0] * 3, z_um=[300, 100, 200], diameter_um=[65, 45, 55],
    ), index=[3, 5, 9])
    # The closest detection has no alternatives. Its label must not be reassigned to the runner-up.
    assert labelled(rows, truth, {"detection_index": np.array([1])}) is None
    data = labelled(rows, truth, {"detection_index": np.array([1, 2, 3]), "test": np.array([11, 22, 33])})
    assert data is not None
    np.testing.assert_array_equal(data["detection_index"], [2, 3])
    np.testing.assert_array_equal(data["test"], [22, 33])
    np.testing.assert_array_equal(data["truth_um"], [[200, 55], [300, 65]])


def test_challengers_score_only_unresolved_peaks_of_eligible_detections():
    indices = torch.tensor([[1, 0, 5, 4, 3, 2]]).expand(3, -1)
    scores = torch.ones((3, 6))
    scores[2, 4:] = -torch.inf
    results = torch.full((3, 6, 4), torch.nan)
    results[:, 0, 0] = 30
    results[:, 0, 2] = torch.tensor([5.99, 6, 3])
    results[0, 1, 0] = 1

    def rescore(rows, cols):
        assert rows.tolist() == [0] * 4 and cols.tolist() == [5, 4, 3, 2]
        results[rows, cols, 0] = torch.tensor([4., 4., 2., 0.])

    focus = SimpleNamespace(
        local=SimpleNamespace(rows=torch.arange(3)), outputs=results,
        candidates=lambda: (indices, scores), choice=torch.zeros(3, dtype=torch.long),
        picked=torch.ones(3, dtype=torch.long), _rescore=rescore,
    )
    rows, cols = RecordingFocus.challengers(focus)
    assert rows.tolist() == [0] and cols.tolist() == [[5, 4, 3, 1]]
    torch.testing.assert_close(results[:, 0, 0], torch.full((3,), 30.))


def profiles(n):
    values = np.zeros((n, 5, len(FEATURES)), dtype=np.float32)
    planes = np.broadcast_to(np.arange(1, 161, 32, dtype=np.float32), (n, 5))
    depth = (planes.astype(np.float64) - 1) * 100
    hit = np.arange(n) % 3
    values[:, :, FEATURES.index("model")] = np.arange(5, 0, -1)
    values[:, :, FEATURES.index("diameter")] = 100
    values[np.arange(n), hit, FEATURES.index("radial")] = 2
    truth = np.stack([depth[np.arange(n), hit], np.full(n, 100)], axis=1)
    return dict(
        detection_index=np.arange(n), planes=planes, values=values,
        attributes=np.ones((n, 3), np.float32), depth_um=depth, truth_um=truth,
    )


def test_training_export_preserves_logits_and_focus_choices(tmp_path):
    pytest.importorskip("sklearn")
    from threadpoolctl import threadpool_limits

    from scripts.train_focus_pairs import arrays, fit, load_examples, validate

    path = tmp_path / "train.npz"
    np.savez(path, **profiles(150))
    train = load_examples([(path, 150)])
    np.savez(path, **profiles(9))
    valid = load_examples([(path, 9)])
    parents = tuple(tmp_path / name for name in ("z", "axial", "diameter"))
    for file in parents:
        file.write_text(file.name)
    out = tmp_path / "pair.json"
    with pytest.raises(ValueError, match="50 comparisons"):
        fit(valid)
    with threadpool_limits(limits=2):
        estimator, n = fit(train)
        assert n == 300
        out.write_text(json.dumps(arrays(estimator, parents), allow_nan=False))
        model = PairRanker(out, torch.device("cpu"), depth=parents[0], axial=parents[1], diameter=parents[2])
        result = validate(valid, estimator, model)
    assert result["changed"] == 6 and result["depth_mae_after_um"] == 0
    assert result["recovered_over_5mm"] == 3 and result["introduced_over_5mm"] == 0


def test_training_rejects_reordered_rows_invalid_measurements_and_reused_sources(tmp_path):
    pytest.importorskip("sklearn")
    from scripts.train_focus_pairs import load_examples, verify_sources

    paths = [tmp_path / "train.npz", tmp_path / "valid.npz"]
    batch = profiles(3)
    batch["detection_index"][1] = 0
    np.savez(paths[0], **batch)
    with pytest.raises(ValueError, match="detection order"):
        load_examples([(paths[0], 3)])
    batch = profiles(3)
    batch["values"][1, 2, 0] = np.nan
    np.savez(paths[0], **batch)
    with pytest.raises(ValueError, match="Invalid values"):
        load_examples([(paths[0], 3)])
    np.savez(paths[1], **profiles(4))
    manifest = tmp_path / "manifest.csv"
    digest = sha256_file(paths[1])
    parents = (paths[1],) * 3
    entries = pd.DataFrame([
        dict(split=p.stem, primary_sha256=str(i) * 64, secondary_sha256="a" * 64,
             profile=p.name, profile_sha256=sha256_file(p), detections=4, rows=i + 3,
             depth_sha256=digest, axial_sha256=digest, diameter_sha256="b" * 64,
             slice_step=16, max_candidates=13, fused_radial_reductions=1)
        for i, p in enumerate(paths)
    ])
    entries.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="reused phase source"):
        verify_sources([manifest], [], parents)
    entries.loc[1, "secondary_sha256"] = "c" * 64
    entries.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="original diameter"):
        verify_sources([manifest], [], parents)
