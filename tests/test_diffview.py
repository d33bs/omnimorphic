import numpy as np
import pytest

from omnimorphic.diffview import classify_label_diff


def _labels():
    before = np.zeros((2, 4, 6), np.uint32)
    before[:, 0:2, 0:2] = 1  # object 1: will be kept
    before[:, 2:4, 0:2] = 2  # object 2: will be deleted
    before[:, 0:2, 3:5] = 3  # object 3: will gain a voxel column
    before[:, 2:4, 3:5] = 4  # object 4: will be split into 4 and 5
    return before


def test_classifies_every_voxel_once_and_counts_each_edit_type():
    before = _labels()
    after = before.copy()
    after[after == 2] = 0  # delete
    after[:, 0:2, 5] = 3  # grow into background
    after[:, 3, 3:5] = 5  # split: lower half gets a new id
    diff = classify_label_diff(before, after)
    counts = diff.counts()
    assert counts["removed"] == 8  # object 2 had 2*2*2 voxels
    assert counts["added"] == 4  # 2 z * 2 y * 1 x
    assert counts["relabelled"] == 4  # 2 z * 1 y * 2 x
    assert counts["changed"] == 16
    stacked = np.stack([diff.unchanged, diff.removed, diff.added, diff.relabelled])
    assert stacked.sum(axis=0).max() == 1  # no voxel in two classes
    foreground = (before > 0) | (after > 0)
    assert stacked.any(axis=0).sum() == foreground.sum()  # none missed
    assert counts["unchanged"] == 20
    assert counts["objects_before"] == 4
    assert counts["objects_after"] == 4  # 2 deleted, 5 created


def test_identical_labels_report_no_change():
    before = _labels()
    diff = classify_label_diff(before, before.copy())
    counts = diff.counts()
    assert counts["changed"] == 0
    assert counts["unchanged"] == int((before > 0).sum())
    assert not diff.removed.any() and not diff.added.any() and not diff.relabelled.any()


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="same shape"):
        classify_label_diff(np.zeros((2, 3, 4)), np.zeros((2, 3, 5)))
