"""Regression tests for the bounded delete, grow, and erode proposals."""

import numpy as np

from omnimorphic.candidates import generate_candidates
from omnimorphic.metrics import instance_metrics
from omnimorphic.refine import select_candidates


def _regions_with_scores(labels, truth, spacing=(1.0, 1.0, 1.0)):
    regions = generate_candidates(labels, spacing)
    scores = {
        c.hypothesis_id: instance_metrics(truth[r.roi], c.labels)["pq"]
        for r in regions
        for c in r.candidates
    }
    return regions, scores


def _materialize(labels, region, candidate):
    """Place a candidate's local labels back into a global volume."""
    view = np.zeros_like(labels)
    view[region.roi] = candidate.labels
    return view


def test_delete_candidate_removes_only_its_own_object():
    labels = np.zeros((3, 3, 12), dtype=np.uint32)
    labels[0:3, 0:3, 1:4] = 1
    labels[0:3, 0:3, 7:10] = 2
    regions = generate_candidates(labels, (1.0, 1.0, 1.0))
    delete = [c for r in regions for c in r.candidates if c.action == "delete"]
    assert {c.hypothesis_id for c in delete} == {"r1:delete", "r2:delete"}
    keep_region = next(r for r in regions if r.region_id == "r1")
    labels_after = next(
        c.labels for c in keep_region.candidates if c.action == "delete"
    )
    roi = keep_region.roi
    np.testing.assert_array_equal(
        labels_after[roi][labels[roi] != 1], labels[roi][labels[roi] != 1]
    )
    assert not np.any(labels_after == 1)


def test_grow_extends_caps_only_and_erode_trims_shell():
    labels = np.zeros((5, 5, 12), dtype=np.uint32)
    labels[1:4, 1:4, 3:6] = 1  # 3x3x3 cube
    labels[1:4, 1:4, 8:10] = 2  # outside r1's ROI
    regions = generate_candidates(labels, (1.0, 1.0, 1.0))
    region = next(r for r in regions if r.region_id == "r1")
    grown = _materialize(
        labels, region, next(c for c in region.candidates if c.action == "grow")
    )
    eroded = _materialize(
        labels, region, next(c for c in region.candidates if c.action == "erode")
    )
    assert np.count_nonzero(grown == 1) == 45  # cube + one x plane per side
    assert np.count_nonzero(grown[1:4, 1:4, 2] == 1) == 9
    assert np.count_nonzero(grown[1:4, 1:4, 6] == 1) == 9
    assert np.count_nonzero(grown == 2) == 0  # object 2 is outside the ROI
    assert np.count_nonzero(eroded == 1) == 1  # only the 6-connected interior survives
    assert eroded[2, 2, 4] == 1


def test_single_voxel_object_grows_only_along_free_axes():
    labels = np.zeros((1, 1, 5), dtype=np.uint32)
    labels[0, 0, 2] = 1
    regions = generate_candidates(labels, (1.0, 1.0, 1.0))
    region = next(r for r in regions if r.region_id == "r1")
    grows = [c for c in region.candidates if c.action == "grow"]
    assert [c.hypothesis_id for c in grows] == ["r1:grow-x"]
    grown = _materialize(labels, region, grows[0])
    assert grown[0, 0, 1] == 1 and grown[0, 0, 3] == 1


def test_grow_never_fills_occupied_voxels():
    labels = np.zeros((5, 5, 8), dtype=np.uint32)
    labels[1:4, 1:4, 1:5] = 1
    labels[:, :, 0] = 2  # blocks the x cap at 0
    regions = generate_candidates(labels, (1.0, 1.0, 1.0))
    region = next(r for r in regions if r.region_id == "r1")
    grown = _materialize(
        labels, region, next(c for c in region.candidates if c.action == "grow")
    )
    assert np.count_nonzero(grown == 1) == 45  # cube + x5 cap only
    assert np.count_nonzero(grown[1:4, 1:4, 5] == 1) == 9
    assert np.count_nonzero(grown == 2) == 25  # blocker intact


def test_selection_accepts_delete_and_improves_local_error():
    truth = np.zeros((3, 3, 12), dtype=np.uint32)
    truth[0:3, 0:3, 1:4] = 1
    labels = truth.copy()
    labels[0:3, 0:3, 7:10] = 2  # 3D false positive away from truth
    regions, scores = _regions_with_scores(labels, truth)
    selected = select_candidates(
        labels, regions, scores, threshold=0, ambiguity_margin=0
    )
    assert selected.decisions["r2:delete"] == "accepted"
    before = instance_metrics(truth, labels)
    after = instance_metrics(truth, selected.labels)
    assert after["fp"] < before["fp"]
    assert after["pq"] > before["pq"]
    np.testing.assert_array_equal(selected.labels[0:3, 0:3, 1:4], truth[0:3, 0:3, 1:4])


def test_selection_accepts_shape_improving_boundary_edit():
    truth = np.zeros((3, 3, 11), dtype=np.uint32)
    truth[0:3, 0:3, 2:6] = 1  # four voxels thick in x
    labels = np.zeros((3, 3, 11), dtype=np.uint32)
    labels[0:3, 0:3, 3:6] = 1  # one cap voxel missing on each end... x2 absent
    regions, scores = _regions_with_scores(labels, truth)
    selected = select_candidates(
        labels, regions, scores, threshold=0, ambiguity_margin=0
    )
    after = instance_metrics(truth, selected.labels)
    # The two-sided x grow adds the missing x2 but also an unneeded x6.
    assert after["tp"] == 1 and after["fp"] == 0 and after["fn"] == 0
    assert after["pq"] == 0.8
    assert selected.decisions["r1:grow-x"] == "accepted"
    assert instance_metrics(truth, labels)["pq"] == 0.75  # the grow improved on keep


def test_adjacent_grows_stay_conflict_safe():
    truth = np.zeros((3, 5, 12), dtype=np.uint32)
    truth[0:3, 2, 2:6] = 1
    truth[0:3, 2, 8:11] = 2
    labels = np.zeros((3, 5, 12), dtype=np.uint32)
    labels[0:3, 2, 3:5] = 1
    labels[0:3, 2, 8:10] = 2
    regions, scores = _regions_with_scores(labels, truth)
    selected = select_candidates(
        labels, regions, scores, threshold=0, ambiguity_margin=0
    )
    assert np.count_nonzero(selected.labels == 1) >= np.count_nonzero(labels == 1)
    np.testing.assert_array_equal(selected.labels[0:3, 2, 8:10], np.full((3, 2), 2))
    metrics = instance_metrics(truth, selected.labels)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 0 and metrics["fn"] == 0
