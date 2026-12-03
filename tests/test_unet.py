import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from omnimorphic.segmenter import instances_from_prediction  # noqa: E402
from omnimorphic.unet import (  # noqa: E402
    UNet3D,
    Volume,
    load_segmenter,
    predict_volume,
    sample_patch,
    save_segmenter,
    train_segmenter,
)

SPACING = (2.0, 0.832, 0.832)
PATCH = (8, 32, 32)


def _blob_volume(seed: int, objects: int = 2) -> Volume:
    """A bright-blob volume with known labels, at the network's resolution."""
    rng = np.random.default_rng(seed)
    shape = (12, 48, 48)
    grid = np.indices(shape).astype(float)
    labels = np.zeros(shape, np.uint32)
    for index in range(objects):
        center = (6, 12 + 22 * index + rng.integers(-2, 3), 24 + rng.integers(-4, 5))
        distance = np.sqrt(
            ((grid[0] - center[0]) * 2.4) ** 2
            + (grid[1] - center[1]) ** 2
            + (grid[2] - center[2]) ** 2
        )
        labels[(distance <= 8) & (labels == 0)] = index + 1
    image = 0.15 + 0.7 * (labels > 0) + 0.04 * rng.standard_normal(shape)
    return Volume.from_arrays(np.clip(image, 0, 1).astype(np.float32), labels, SPACING)


def test_network_returns_foreground_and_distance_logits_at_input_size():
    model = UNet3D(width=4)
    out = model(torch.zeros(2, 1, 8, 32, 32))
    assert out.shape == (2, 2, 8, 32, 32)


def test_volume_precomputes_foreground_and_distance_targets():
    volume = _blob_volume(0)
    assert volume.foreground.dtype == np.float32
    assert set(np.unique(volume.foreground)) == {0.0, 1.0}
    assert volume.distance.max() == pytest.approx(1.0)
    assert volume.distance[volume.foreground == 0].max() == 0.0


def test_sample_patch_has_the_requested_size_even_for_a_small_volume():
    volume = _blob_volume(0)
    rng = np.random.default_rng(0)
    image, foreground, distance = sample_patch(volume, (16, 64, 64), rng, 0.7)
    assert image.shape == foreground.shape == distance.shape == (16, 64, 64)


def test_sample_patch_often_contains_foreground_when_biased_towards_it():
    volume = _blob_volume(1)
    rng = np.random.default_rng(0)
    hits = [sample_patch(volume, PATCH, rng, 1.0)[1].any() for _ in range(20)]
    assert all(hits)


def test_training_is_repeatable_and_reduces_the_loss():
    volumes = [_blob_volume(0), _blob_volume(1)]
    first, history = train_segmenter(
        volumes, steps=40, patch=PATCH, batch_size=2, width=4, seed=0
    )
    second, again = train_segmenter(
        volumes, steps=40, patch=PATCH, batch_size=2, width=4, seed=0
    )
    assert history == again
    assert np.mean(history[-8:]) < np.mean(history[:8])
    for name, tensor in first.state_dict().items():
        assert torch.equal(tensor, second.state_dict()[name])


def test_prediction_covers_the_whole_volume_and_stays_in_range():
    volume = _blob_volume(0)
    model = UNet3D(width=4)
    foreground, distance = predict_volume(model, volume.image, patch=PATCH)
    assert foreground.shape == distance.shape == volume.image.shape
    assert foreground.min() >= 0.0 and foreground.max() <= 1.0
    assert distance.min() >= 0.0 and distance.max() <= 1.0


def test_one_window_prediction_equals_the_direct_forward_pass():
    image = _blob_volume(0).image[:8, :32, :32]
    model = UNet3D(width=4).eval()
    foreground, distance = predict_volume(model, image, patch=PATCH)
    with torch.no_grad():
        out = model(torch.from_numpy(image)[None, None])
    assert np.allclose(foreground, torch.sigmoid(out[0, 0]).numpy(), atol=1e-5)
    assert np.allclose(distance, torch.sigmoid(out[0, 1]).numpy(), atol=1e-5)


def test_network_rejects_depth_not_divisible_by_pooling_stride():
    with pytest.raises(ValueError, match="input sizes must be multiples"):
        UNet3D(width=4)(torch.zeros(1, 1, 6, 32, 32))


def test_tiled_prediction_needs_no_particular_volume_size():
    image = np.random.default_rng(0).random((11, 45, 53)).astype(np.float32)
    model = UNet3D(width=4)
    foreground, _ = predict_volume(model, image, patch=PATCH)
    assert foreground.shape == image.shape


def test_a_trained_network_finds_the_blobs_and_separates_instances():
    volumes = [_blob_volume(seed) for seed in range(4)]
    model, _ = train_segmenter(
        volumes, steps=250, patch=PATCH, batch_size=4, width=6, seed=0
    )
    held_out = _blob_volume(9)
    foreground, distance = predict_volume(model, held_out.image, patch=PATCH)
    inside = foreground[held_out.foreground > 0].mean()
    outside = foreground[held_out.foreground == 0].mean()
    assert inside > 0.7 and outside < 0.2
    labels = instances_from_prediction(foreground, distance, SPACING, min_voxels=30)
    assert len(np.unique(labels[labels > 0])) == 2


def test_saved_weights_reload_to_the_same_predictions(tmp_path):
    volumes = [_blob_volume(0)]
    model, history = train_segmenter(
        volumes, steps=6, patch=PATCH, batch_size=1, width=4, seed=3
    )
    path = tmp_path / "segmenter.safetensors"
    save_segmenter(model, path, {"width": 4, "steps": 6, "seed": 3, "loss": history})
    reloaded, receipt = load_segmenter(path)
    image = volumes[0].image
    before = predict_volume(model.eval(), image, patch=PATCH)
    after = predict_volume(reloaded, image, patch=PATCH)
    assert np.allclose(before[0], after[0]) and np.allclose(before[1], after[1])
    assert receipt["width"] == 4 and receipt["steps"] == 6
    assert json.loads(path.with_suffix(".json").read_text()) == receipt
