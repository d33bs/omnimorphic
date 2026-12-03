import numpy as np
import pytest

from omnimorphic.metrics import instance_metrics
from omnimorphic.segmenter import (
    distance_targets,
    downsample_image,
    downsample_labels,
    instances_from_prediction,
    upsample_labels,
)

SPACING = (1.0, 1.0, 1.0)


def _ball(shape, center, radius):
    grid = np.indices(shape).astype(float)
    return sum((grid[i] - center[i]) ** 2 for i in range(3)) <= radius**2


def _two_touching():
    shape = (24, 24, 40)
    first = _ball(shape, (12, 12, 14), 7)
    second = _ball(shape, (12, 12, 26), 7)
    grid = np.indices(shape).astype(float)
    nearer_first = np.abs(grid[2] - 14) <= np.abs(grid[2] - 26)
    reference = np.zeros(shape, np.uint32)
    reference[(first | second) & nearer_first] = 1
    reference[(first | second) & ~nearer_first] = 2
    return reference


def test_downsample_image_averages_xy_blocks_and_keeps_z():
    raw = np.arange(2 * 8 * 12, dtype=np.uint16).reshape(2, 8, 12)
    low = downsample_image(raw, 4)
    assert low.shape == (2, 2, 3) and low.dtype == np.float32
    assert low[1, 1, 2] == pytest.approx(raw[1, 4:8, 8:12].mean())


def test_downsample_image_drops_a_partial_edge_block():
    assert downsample_image(np.zeros((2, 10, 13), np.uint16), 4).shape == (2, 2, 3)


def test_downsample_labels_samples_the_centre_of_each_block():
    labels = np.zeros((1, 8, 8), np.uint32)
    labels[0, 2, 2] = 5  # the sampled voxel of the first block
    labels[0, 0, 0] = 9  # a corner voxel that is not sampled
    low = downsample_labels(labels, 4)
    assert low.shape == (1, 2, 2) and low[0, 0, 0] == 5


def test_downsample_labels_and_images_agree_on_shape_for_awkward_sizes():
    for y, x in ((1048, 731), (986, 720), (1202, 720)):
        raw = np.zeros((2, y, x), np.uint16)
        assert (
            downsample_image(raw, 4).shape
            == downsample_labels(raw.astype(np.uint32), 4).shape
        )


def test_upsample_labels_restores_the_original_shape_and_repeats_blocks():
    low = np.array([[[1, 2], [3, 0]]], np.uint32)
    full = upsample_labels(low, (1, 9, 10), 4)
    assert full.shape == (1, 9, 10) and full.dtype == np.uint32
    assert (full[0, :4, :4] == 1).all() and (full[0, :4, 4:8] == 2).all()
    assert (full[0, 4:8, :4] == 3).all() and (full[0, 4:8, 4:8] == 0).all()
    assert (full[0, 8, :4] == 3).all()  # the edge strip copies the nearest block


def test_distance_targets_peak_at_each_objects_centre_and_vanish_outside():
    target = distance_targets(_two_touching(), SPACING)
    reference = _two_touching()
    assert target.dtype == np.float32
    assert target[reference == 0].max() == 0.0
    for label in (1, 2):
        assert target[reference == label].max() == pytest.approx(1.0)


def test_distance_targets_are_normalized_per_object_so_the_contact_is_a_valley():
    target = distance_targets(_two_touching(), SPACING)
    assert target[12, 12, 14] > 0.8 and target[12, 12, 26] > 0.8
    assert target[12, 12, 20] < 0.4  # the contact between the two objects


def test_distance_targets_respect_anisotropic_spacing():
    labels = np.zeros((9, 9, 9), np.uint32)
    labels[1:8, 1:8, 1:8] = 1
    target = distance_targets(labels, (4.0, 1.0, 1.0))
    # One z step is four times as far as one y step, so z reaches the edge sooner.
    assert target[2, 4, 4] > target[4, 2, 4]


def test_instances_split_two_touching_objects_from_a_clean_prediction():
    reference = _two_touching()
    foreground = (reference > 0).astype(np.float32)
    distance = distance_targets(reference, SPACING)
    labels = instances_from_prediction(foreground, distance, SPACING, min_voxels=20)
    assert len(np.unique(labels[labels > 0])) == 2
    assert instance_metrics(reference, labels)["pq"] > 0.9


def test_instances_keep_one_object_as_one():
    reference = np.zeros((24, 24, 24), np.uint32)
    reference[_ball((24, 24, 24), (12, 12, 12), 7)] = 1
    labels = instances_from_prediction(
        (reference > 0).astype(np.float32),
        distance_targets(reference, SPACING),
        SPACING,
        min_voxels=20,
    )
    assert len(np.unique(labels[labels > 0])) == 1


def test_instances_drop_specks_below_the_minimum_size():
    reference = np.zeros((24, 24, 40), np.uint32)
    reference[_ball((24, 24, 40), (12, 12, 12), 6)] = 1
    reference[2:4, 2:4, 30:32] = 2  # 8 voxels
    labels = instances_from_prediction(
        (reference > 0).astype(np.float32),
        distance_targets(reference, SPACING),
        SPACING,
        min_voxels=50,
    )
    assert len(np.unique(labels[labels > 0])) == 1


def test_a_foreground_region_with_no_distance_peak_still_becomes_an_object():
    foreground = np.zeros((16, 16, 16), np.float32)
    foreground[4:12, 4:12, 4:12] = 1
    labels = instances_from_prediction(
        foreground, np.zeros_like(foreground), SPACING, min_voxels=20
    )
    assert len(np.unique(labels[labels > 0])) == 1


def test_labels_are_numbered_from_one_without_gaps():
    reference = _two_touching()
    labels = instances_from_prediction(
        (reference > 0).astype(np.float32),
        distance_targets(reference, SPACING),
        SPACING,
        min_voxels=20,
    )
    assert sorted(np.unique(labels[labels > 0])) == [1, 2]
