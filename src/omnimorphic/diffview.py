"""Voxel-level comparison of two instance label volumes, for diff figures."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LabelDiff:
    """Boolean masks that partition every voxel that is foreground in either volume."""

    unchanged: np.ndarray  # same object id before and after
    removed: np.ndarray  # object before, background after (delete, erode)
    added: np.ndarray  # background before, object after (grow)
    relabelled: np.ndarray  # object before and after, different id (split, merge)
    objects_before: int
    objects_after: int

    def counts(self) -> dict[str, int]:
        """Voxel counts per class, plus total changed voxels and object counts."""
        removed, added = int(self.removed.sum()), int(self.added.sum())
        relabelled = int(self.relabelled.sum())
        return {
            "unchanged": int(self.unchanged.sum()),
            "removed": removed,
            "added": added,
            "relabelled": relabelled,
            "changed": removed + added + relabelled,
            "objects_before": self.objects_before,
            "objects_after": self.objects_after,
        }


def classify_label_diff(before: np.ndarray, after: np.ndarray) -> LabelDiff:
    """Compare label volumes voxel by voxel. Zero is background."""
    before, after = np.asarray(before), np.asarray(after)
    if before.shape != after.shape:
        raise ValueError(
            f"label volumes must have the same shape: {before.shape} vs {after.shape}"
        )
    was, is_ = before > 0, after > 0
    same = before == after
    return LabelDiff(
        unchanged=was & is_ & same,
        removed=was & ~is_,
        added=~was & is_,
        relabelled=was & is_ & ~same,
        objects_before=int(np.unique(before[was]).size),
        objects_after=int(np.unique(after[is_]).size),
    )
