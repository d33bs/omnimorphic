import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")

from omnimorphic.learning import (
    LearnedBundle,
    TrainingVolume,
    _observation_crops,
    _window,
    train_bundle,
)


def test_observation_crop_reaches_label_outside_origin():
    labels = np.zeros((4, 8, 256), dtype=np.uint32)
    labels[2, 4, 220] = 1
    data = TrainingVolume(labels.astype(np.float32), labels, labels.copy(), (1, 1, 1))
    windows = _observation_crops(data, seed=7)
    assert windows == _observation_crops(data, seed=7)
    crop = labels[_window(windows[0])]
    assert crop.shape == (4, 8, 96)
    assert np.count_nonzero(crop) == 1


def volume():
    labels = np.zeros((6, 8, 8), dtype=np.int32)
    labels[1:4, 2:5, 2:5] = 1
    image = (labels > 0).astype(np.float32)
    return TrainingVolume(image, labels, labels.copy(), (2.0, 1.0, 1.0))


def test_training_gradients_and_fresh_load(tmp_path):
    import torch

    torch.set_num_threads(1)
    v = volume()
    bundle = train_bundle([v], steps=2, width=4, seed=7, validation=[v])
    assert bundle.renderer_steps == 2
    assert bundle.scorer_steps == {"direct": 2, "predictive": 2}
    assert bundle.renderer_gradient_norm > 0
    assert bundle.scorer_gradient_norm["direct"] > 0
    assert bundle.scorer_gradient_norm["predictive"] > 0
    rendered = bundle.render(v.labels, v.spacing)
    assert rendered.shape == v.image.shape
    path = tmp_path / "bundle.safetensors"
    bundle.save(path)
    loaded = LearnedBundle.load(path)
    np.testing.assert_allclose(rendered, loaded.render(v.labels, v.spacing), atol=1e-6)


def test_valid_mask_and_repeatability():
    import torch

    torch.set_num_threads(1)
    v = volume()
    valid = np.zeros_like(v.labels, dtype=bool)
    valid[1:4, 2:5, 2:5] = True
    masked = TrainingVolume(v.image, v.labels, v.baseline, v.spacing, valid)
    a = train_bundle([masked], steps=1, width=4, seed=3)
    b = train_bundle([masked], steps=1, width=4, seed=3)
    np.testing.assert_array_equal(
        a.render(v.labels, v.spacing), b.render(v.labels, v.spacing)
    )
    assert a.validation_reconstruction is None


def test_scoring_and_checkpoint_resume(tmp_path):
    from types import SimpleNamespace

    import torch

    torch.set_num_threads(1)
    v = volume()
    checkpoint = tmp_path / "train.pt"
    train_bundle([v], steps=1, width=4, seed=11, checkpoint=checkpoint)
    resumed = train_bundle(
        [v], steps=2, width=4, seed=11, checkpoint=checkpoint, resume=True
    )
    direct = train_bundle([v], steps=2, width=4, seed=11)
    np.testing.assert_array_equal(
        resumed.render(v.labels, v.spacing), direct.render(v.labels, v.spacing)
    )
    for name in ("direct", "predictive"):
        for key, value in direct.scorers[name].state_dict().items():
            torch.testing.assert_close(
                resumed.scorers[name].state_dict()[key], value, rtol=0, atol=0
            )
    region = SimpleNamespace(
        candidates=(
            SimpleNamespace(labels=v.baseline),
            SimpleNamespace(labels=np.zeros_like(v.labels)),
        )
    )
    for method in ("direct", "predictive"):
        scores, residuals = resumed.score(method, region, v.image, v.spacing)
        assert len(scores) == len(residuals) == 2
        assert np.isfinite(scores).all()
        assert np.isfinite(residuals).all()


@pytest.mark.parametrize("interrupt_after", [2, 5, 8])
def test_periodic_checkpoint_restores_interrupted_scorers(
    tmp_path, monkeypatch, interrupt_after
):
    import torch

    import omnimorphic.learning as learning

    torch.set_num_threads(1)
    v = volume()
    expected = train_bundle([v], steps=3, width=4, seed=13)
    checkpoint = tmp_path / "progress.pt"
    replace = learning.os.replace
    writes = 0

    def interrupt(source, destination):
        nonlocal writes
        replace(source, destination)
        writes += 1
        if writes == interrupt_after:
            raise RuntimeError("interrupted after checkpoint write")

    monkeypatch.setattr(learning.os, "replace", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        train_bundle(
            [v], steps=3, width=4, seed=13, checkpoint=checkpoint, checkpoint_interval=1
        )
    monkeypatch.setattr(learning.os, "replace", replace)
    restored = train_bundle(
        [v], steps=3, width=4, seed=13, checkpoint=checkpoint, resume=True
    )
    for name in ("renderer", "direct", "predictive"):
        actual = restored.renderer if name == "renderer" else restored.scorers[name]
        reference = expected.renderer if name == "renderer" else expected.scorers[name]
        for key, value in reference.state_dict().items():
            torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)


def test_checkpoint_rejects_changed_inputs(tmp_path):
    import torch

    torch.set_num_threads(1)
    v = volume()
    checkpoint = tmp_path / "progress.pt"
    train_bundle([v], steps=1, width=4, checkpoint=checkpoint)
    changed = TrainingVolume(v.image + 0.1, v.labels, v.baseline, v.spacing)
    with pytest.raises(ValueError, match="checkpoint"):
        train_bundle([changed], steps=2, width=4, checkpoint=checkpoint, resume=True)


def test_selected_renderer_is_frozen_before_matched_scorers(tmp_path):
    import torch

    torch.set_num_threads(1)
    v = volume()
    # Dark foreground makes the training-fitted analytic renderer distinct
    # from its default parameters, and a perfect analytic reconstruction wins.
    dark = TrainingVolume(v.image * 0.3, v.labels, v.baseline, v.spacing)
    bundle = train_bundle([dark], validation=[dark], steps=1, width=4, seed=8)
    assert bundle.validation_reconstruction is not None
    assert bundle.use_analytic
    assert bundle.analytic_renderer.foreground == pytest.approx(0.3)
    assert all(not p.requires_grad for p in bundle.renderer.parameters())
    assert bundle.candidate_provenance["real_baseline"] > 0
    path = tmp_path / "selected.safetensors"
    bundle.save(path)
    loaded = LearnedBundle.load(path)
    assert loaded.use_analytic
    assert loaded.analytic_renderer.foreground == pytest.approx(0.3)
    np.testing.assert_array_equal(
        bundle.render(v.labels, v.spacing), loaded.render(v.labels, v.spacing)
    )


def test_scorer_ignores_invalid_voxels_in_pooling():
    import torch

    from omnimorphic.learning import CandidateScorer

    torch.manual_seed(2)
    scorer = CandidateScorer(4).eval()
    shape = (1, 1, 3, 4, 4)
    image = torch.zeros(shape)
    features = torch.zeros((1, 3, *shape[2:]))
    spacing = torch.ones_like(features)
    auxiliary = torch.zeros_like(features)
    valid = torch.zeros_like(image, dtype=torch.bool)
    valid[..., 1:2, 1:3, 1:3] = True
    original = scorer(image, features, spacing, auxiliary, valid)
    image[~valid] = 100
    changed = scorer(image, features, spacing, auxiliary, valid)
    torch.testing.assert_close(original, changed)


def test_patches_expose_candidate_actions():
    from omnimorphic.learning import TrainingVolume, _patches

    z, y, x = np.indices((4, 20, 20))
    label = ((z - 2) ** 2 * 4 + (y - 10) ** 2 + (x - 10) ** 2 < 30).astype(np.uint32)
    labels = np.where(label, 1, 0).astype(np.uint32)
    baseline = labels.copy()
    baseline[1:4, 1:4, 15:18] = 2  # a phantom object: delete candidates must exist
    volume = TrainingVolume(
        labels.astype(np.float32), labels, baseline, (1.0, 1.0, 1.0)
    )
    actions = [
        action
        for _, candidates, provenance in _patches(volume)
        if provenance == "real_baseline"
        for _, action in candidates
    ]
    assert "delete" in actions


def test_pair_weights_boost_delete_pairs():
    from omnimorphic.learning import _pair_weights

    assert _pair_weights(["grow", "grow", "keep"], 1.0) == [1.0, 1.0, 1.0]
    weights = _pair_weights(["delete", "keep", "grow"], 4.0)
    assert weights == [4.0, 4.0, 1.0]
    with pytest.raises(ValueError, match="at least 1"):
        _pair_weights(["keep"], 0.5)


def test_reconstruction_compares_learned_and_analytic_renderers():
    import torch

    torch.set_num_threads(1)
    v = volume()
    bundle = train_bundle([v], steps=2, width=4, seed=7, validation=[v])
    result = bundle.reconstruction([v], seed=7)
    assert result["volumes"] == 1 and result["crops"] >= 1
    assert result["learned_l1"] >= 0.0 and result["analytic_l1"] >= 0.0
    # Training records the same numbers, so the check is the training check.
    assert result["learned_l1"] == pytest.approx(
        bundle.validation_reconstruction["learned_l1"]
    )
    assert result["analytic_l1"] == pytest.approx(
        bundle.validation_reconstruction["analytic_l1"]
    )


def test_reconstruction_does_not_change_the_bundle():
    import torch

    torch.set_num_threads(1)
    v = volume()
    bundle = train_bundle([v], steps=2, width=4, seed=7)
    assert bundle.validation_reconstruction is None
    before = bundle.use_analytic
    bundle.reconstruction([v], seed=7)
    assert bundle.use_analytic is before
    assert bundle.validation_reconstruction is None


def test_reconstruction_needs_a_volume_with_valid_voxels():
    import torch

    torch.set_num_threads(1)
    v = volume()
    bundle = train_bundle([v], steps=2, width=4, seed=7)
    with pytest.raises(ValueError, match="no volume"):
        bundle.reconstruction([], seed=7)
    empty = TrainingVolume(
        v.image, v.labels, v.baseline, v.spacing, np.zeros(v.image.shape, bool)
    )
    with pytest.raises(ValueError, match="valid voxel"):
        bundle.reconstruction([empty], seed=7)
