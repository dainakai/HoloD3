"""Guard the split, optical measurements, validation policy and export of the rim model."""
import argparse
import json

import numpy as np
import pandas as pd
import pytest
import torch

from holod3.artifacts import sha256_file
from scripts import train_rim_correction as trainer
from scripts.train_rim_correction import Samples, evaluate, export, matched_rows, measure, sources
from src.depth.pairwise import PAIR_FORMAT
from src.diam.rim import FEATURES, RimCorrection, RimNet, RimSampler


def fixture_data(root):
    roi = root / "roi.csv"
    pd.DataFrame(dict(
        frame=[1, 1, 2, 2], w=[11, 31] * 2, h=[12, 31] * 2,
        diameter_um=[100., 300.] * 2, diameter_px=[10., 30.] * 2,
    )).to_csv(roi, index=False)
    diameter = root / "area.pt"
    diameter.write_text("frozen phase measurements")
    pair = root / "comparison.json"
    pair.write_text(json.dumps(dict(format=PAIR_FORMAT, parents=["1" * 64, "2" * 64, sha256_file(diameter)])))
    items = []
    for i, split in enumerate(("train", "valid"), 1):
        p = root / f"{i}.npz"
        np.savez(
            p, x=np.full((2, 3, 64, 64), 126 + i, np.uint8),
            target=np.array([[300, 5, 6, -25], [100, 4, 3, 40]], dtype=np.float32), detection_index=np.array([1, 0]),
        )
        items.append(dict(
            frame=i, split=split, profile=p.name, rows=2, detections=2,
            primary_sha256=str(i + 2) * 64, secondary_sha256=str(i + 4) * 64,
            axial_sha256="2" * 64, depth_sha256="1" * 64, profile_sha256=sha256_file(p), roi_sha256=sha256_file(roi),
            slice_step=16, max_candidates=13, fused_radial_reductions=1,
        ))
    manifest = root / "manifest.csv"
    pd.DataFrame(items).to_csv(manifest, index=False)
    return manifest, roi, pair, diameter


def test_frozen_sampler_uses_predictions_only(tmp_path):
    manifest, roi, pair, diameter = fixture_data(tmp_path)
    data = sources([manifest], [roi], [], pair, diameter)
    assert len(data["train"]) == len(data["valid"]) == 1
    item = data["train"][0]

    class Area:
        def measurement(self, pixels):
            assert pixels.shape == (2, 3, 64, 64)
            return torch.tensor([80., 101.]), torch.ones(2), torch.zeros(2, 16, 16)

    device = torch.device("cpu")
    model = Area(), 1.0, RimSampler(device), device
    batch = measure(*model, *item)
    assert batch.eligible.tolist() == [False, True]
    np.testing.assert_array_equal(batch.error, [[-25, 0], [40, 1]])
    # Replace all targets. Only labels and evaluations can change.
    path = tmp_path / "1.npz"
    with np.load(path) as old:
        values = dict(old)
    values["target"] += 10
    np.savez(path, **values)
    new = measure(*model, *item)
    np.testing.assert_array_equal(batch.x, new.x)
    np.testing.assert_array_equal(batch.eligible, new.eligible)
    assert not np.array_equal(batch.error, new.error)
    with pytest.raises(ValueError, match="modified profile"):
        sources([manifest], [roi], [], pair, diameter)


def test_manifest_sources_and_detection_bounds(tmp_path):
    manifest, roi, pair, diameter = fixture_data(tmp_path)
    with pytest.raises(ValueError, match="one ROI"):
        sources([manifest], [], [], pair, diameter)
    with pytest.raises(ValueError, match="reused"):
        sources([manifest], [roi], [manifest], pair, diameter)
    with pytest.raises(ValueError, match="same focus"):
        sources([manifest], [roi], [], pair, roi)
    with pytest.raises(ValueError, match="ROI hash"):
        sources([manifest], [diameter], [], pair, diameter)
    with pytest.raises(ValueError, match="incomplete ROI"):
        matched_rows(tmp_path, roi, pd.read_csv(manifest).assign(detections=3))
    np.savez(tmp_path / "1.npz", detection_index=np.array([1, 2]))
    with pytest.raises(ValueError, match="detection indices"):
        matched_rows(tmp_path, roi, pd.read_csv(manifest))


def test_each_acquisition_and_small_particles_must_benefit():
    x = np.zeros((100, len(FEATURES)), dtype=np.float32)
    b = Samples(x, np.ones((100, 2)), np.ones(100, bool), np.arange(100) % 50 == 0, np.full(10, 10))
    pred = np.full_like(b.error, -0.8)
    assert evaluate(b, pred, [50, 50], 1)["eligible"]
    pred[0, 1] = 0.1
    assert not evaluate(b, pred, [50, 50], 1)["eligible"]
    pred[0, 1] = -0.8
    b.error[1, 1] = -19.5
    result = evaluate(b, pred, [50, 50], 1)
    assert result["change_um"] < 0 and result["groups"][0]["tail_after"] == 1 and not result["eligible"]
    with pytest.raises(ValueError, match="groups"):
        evaluate(b, pred, [50, 40], 1)


def test_restricted_rim_export(tmp_path):
    _, _, pair, _ = fixture_data(tmp_path)
    dest = tmp_path / "output.pt"
    state = RimNet().state_dict()
    export(dest, pair, dict(depth=state, diameter=state))
    assert set(torch.load(dest, map_location="cpu", weights_only=True)) == {
        "format", "columns", "comparison_sha256", "depth", "diameter",
    }
    instance = RimCorrection(dest, pair, torch.device("cpu"))
    assert instance.depth is instance.diameter


@pytest.mark.parametrize("blocked", [True, False])
def test_two_final_rim_networks_share_one_validation_and_must_pass_together(tmp_path, monkeypatch, blocked):
    _, _, pair, _ = fixture_data(tmp_path)
    rng = np.random.default_rng(12)
    x = rng.normal(size=(24, len(FEATURES))).astype(np.float32)
    target = rng.normal(size=(24, 2))
    data = Samples(x, target, np.arange(24) != 0, np.zeros(24, bool), np.full(3, 8))
    valid = Samples(x + 1, target + 5, data.eligible, data.small, data.counts)
    args = argparse.Namespace(
        output=tmp_path, steps=3, eval_every=1, device="cpu", seed=11, ensemble_seed=32, lr=0.002, batch=8,
    )
    predictions = []

    def validation(b, delta, groups, j):
        assert b is valid and groups == [24]
        assert j == len(predictions)
        predictions.append(delta)
        return {"eligible": not (blocked and j == 1)}

    monkeypatch.setattr(trainer, "evaluate", validation)
    best, states = trainer.fit(args, data, valid, [24])
    assert len(predictions) == 2 and predictions[0] is predictions[1]
    assert (predictions[0][0] == 0).all()
    records = (tmp_path / "curve.jsonl").read_text().splitlines()
    assert len(records) == 1 and json.loads(records[0])["step"] == args.steps
    if blocked:
        assert not best and not states
        return
    assert set(best) == {"depth", "diameter"}
    dest = tmp_path / "ensemble.pt"
    export(dest, pair, states)
    loaded = RimCorrection(dest, pair, torch.device("cpu"))
    expected = []
    for member, seed in zip(loaded.depth.members, (11, 32), strict=True):
        _, model = next(trainer.updates(args, data, seed, args.steps))
        torch.testing.assert_close(member.state_dict(), model.state_dict(), rtol=0, atol=0)
        expected.append(trainer.predict(model, valid, torch.device("cpu")))
    assert not np.array_equal(*expected)
    np.testing.assert_array_equal(predictions[0], (expected[0] + expected[1]) * 0.5)


def test_single_rim_keeps_per_target_selection(tmp_path, monkeypatch):
    args = argparse.Namespace(
        output=tmp_path, steps=3, eval_every=2, device="cpu", seed=13, ensemble_seed=None, lr=0.002, batch=8,
    )
    x = np.random.default_rng(224).normal(size=(20, len(FEATURES))).astype(np.float32)
    data = Samples(x, np.ones((20, 2)), np.ones(20, bool), np.zeros(20, bool), np.full(2, 10))
    changes = iter([-3., -1., -2., -4.])
    monkeypatch.setattr(trainer, "evaluate", lambda *a: dict(eligible=True, change_um=next(changes)))
    best, states = trainer.fit(args, data, data, [20])
    assert best["depth"]["step"] == 2 and best["diameter"]["step"] == 3
    for step, model in trainer.updates(args, data, args.seed, args.eval_every):
        torch.testing.assert_close(states["depth" if step == 2 else "diameter"], model.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("second", [11, 2**32 + 11, -1])
def test_ensemble_rejects_invalid_or_aliased_seeds_before_loading_data(second):
    args = argparse.Namespace(steps=3, batch=8, eval_every=1, lr=0.002, seed=11, ensemble_seed=second)
    with pytest.raises(ValueError, match="distinct"):
        trainer.train(args)


@pytest.mark.parametrize("eligible", [False, True])
def test_cosine_fit_validates_only_the_final_mean(tmp_path, monkeypatch, eligible):
    _, _, pair, _ = fixture_data(tmp_path)
    rng = np.random.default_rng(226)
    data = Samples(
        rng.normal(size=(32, 128)).astype(np.float32), rng.normal(size=(32, 2)),
        np.arange(32) != 0, np.zeros(32, bool), np.full(4, 8),
    )
    original = data.x.copy()
    valid = Samples(data.x + 2, data.error, data.eligible, data.small, data.counts)
    args = argparse.Namespace(
        output=tmp_path, steps=3, eval_every=1, device="cpu", seed=7, ensemble_seed=16,
        cosine_ensemble=True, lr=0.002, batch=8,
    )
    predictions = []

    def validate(samples, values, groups, target):
        assert samples is valid and groups == [32] and len(predictions) == target
        predictions.append(values)
        return {"eligible": eligible or target == 0}

    monkeypatch.setattr(trainer, "evaluate", validate)
    best, states = trainer.fit(args, data, valid, [32])
    np.testing.assert_array_equal(original, data.x)
    assert len(predictions) == 2 and predictions[0] is predictions[1]
    assert (predictions[0][0] == 0).all()
    if not eligible:
        assert not best and not states
        return
    export(tmp_path / "cosine.pt", pair, states)
    model = RimCorrection(tmp_path / "cosine.pt", pair, torch.device("cpu"))
    views = []
    for view, samples in [(model.depth.radial, data), (model.depth.cosine, trainer.cosine_samples(data))]:
        for seed, member in zip((7, 16), view.members, strict=True):
            _, trained = next(trainer.updates(args, samples, seed, args.steps))
            torch.testing.assert_close(member.state_dict(), trained.state_dict(), atol=0, rtol=0)
        val = trainer.cosine_samples(valid) if view is model.depth.cosine else valid
        views.append(trainer.predict(view, val, torch.device("cpu")))
    np.testing.assert_allclose(predictions[0], (views[0] + views[1]) * 0.5, atol=1e-5, rtol=1e-5)


def test_cosine_fit_requires_two_distinct_initializations():
    args = argparse.Namespace(steps=1, batch=16, eval_every=1, lr=0.002, cosine_ensemble=True, ensemble_seed=None)
    with pytest.raises(ValueError, match="requires --ensemble-seed"):
        trainer.train(args)


@pytest.mark.parametrize("eligible", [True, False])
def test_angular_fit_reuses_original_members_and_eligibility(tmp_path, monkeypatch, eligible):
    from dataclasses import replace

    from src.diam.rim import SHAPE_FEATURES

    _, _, pair, _ = fixture_data(tmp_path)
    rng = np.random.default_rng(279)
    data = Samples(
        rng.normal(size=(32, len(SHAPE_FEATURES))).astype(np.float32), rng.normal(size=(32, 2)),
        np.arange(32) != 0, np.arange(32) < 8, np.full(4, 8),
    )
    original = data.x.copy()
    valid = replace(data, x=data.x + .1)
    args = argparse.Namespace(
        output=tmp_path, steps=3, eval_every=1, device="cpu", seed=7, ensemble_seed=16,
        shape_ensemble=True, lr=0.002, batch=8,
    )
    predictions = []

    def validate(samples, values, groups, target):
        assert samples is valid and groups == [32] and len(predictions) == target
        predictions.append(values)
        return {"eligible": eligible or target == 0}

    monkeypatch.setattr(trainer, "evaluate", validate)
    best, states = trainer.fit(args, data, valid, [32])
    np.testing.assert_array_equal(original, data.x)
    assert len(predictions) == 2 and predictions[0] is predictions[1]
    assert (predictions[0][0] == 0).all()
    if not eligible:
        assert not best and not states
        return
    export(tmp_path / "shape.pt", pair, states)
    loaded = RimCorrection(tmp_path / "shape.pt", pair, torch.device("cpu"))
    expected = trainer.predict(loaded.depth, valid, torch.device("cpu"))
    np.testing.assert_array_equal(predictions[0], expected)
    ordinary = replace(data, x=data.x[:, :len(FEATURES)].copy())
    angular = trainer.cosine_samples(data)
    assert angular.eligible is data.eligible and angular.error is data.error
    np.testing.assert_array_equal(angular.x[:, :128], trainer.cosine_samples(ordinary).x)
    for view, samples in [(loaded.depth.radial, ordinary), (loaded.depth.shape, angular)]:
        for seed, member in zip((7, 16), view.members, strict=True):
            _, trained = next(trainer.updates(args, samples, seed, args.steps))
            torch.testing.assert_close(member.state_dict(), trained.state_dict(), rtol=0, atol=0)
    batch = torch.from_numpy(data.x)
    np.testing.assert_allclose(loaded.depth.transform(batch).numpy(), angular.x, rtol=1.e-6, atol=1.e-6)


def test_angular_training_guards_views_and_input_width():
    args = argparse.Namespace(steps=1, batch=8, eval_every=1, lr=.002, shape_ensemble=True, ensemble_seed=None)
    with pytest.raises(ValueError, match="requires --ensemble-seed"):
        trainer.train(args)
    args.cosine_ensemble = True
    with pytest.raises(ValueError, match="either"):
        trainer.train(args)
    data = Samples(np.zeros((2, 145)), np.zeros((2, 2)), np.ones(2, bool), np.ones(2, bool), np.array([2]))
    with pytest.raises(ValueError, match="number"):
        trainer.cosine_samples(data)
