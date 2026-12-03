"""Instance matching and physical morphology."""

from contextlib import suppress

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist


def instance_metrics(
    reference: np.ndarray, prediction: np.ndarray, valid: np.ndarray | None = None
) -> dict[str, float | int]:
    """Compute one-to-one IoU matching at strict 0.5 and 0.75 thresholds."""
    reference = np.asarray(reference)
    prediction = np.asarray(prediction)
    if reference.shape != prediction.shape:
        raise ValueError("shape mismatch")
    if valid is not None:
        reference = reference[np.asarray(valid, dtype=bool)]
        prediction = prediction[np.asarray(valid, dtype=bool)]
    ref_ids, ref_counts = np.unique(reference[reference > 0], return_counts=True)
    pred_ids, pred_counts = np.unique(prediction[prediction > 0], return_counts=True)
    both = (reference > 0) & (prediction > 0)
    pairs, intersections = np.unique(
        np.stack((reference[both], prediction[both]), axis=1),
        axis=0,
        return_counts=True,
    )
    ref_index = np.searchsorted(ref_ids, pairs[:, 0])
    pred_index = np.searchsorted(pred_ids, pairs[:, 1])
    ious = intersections / (
        ref_counts[ref_index] + pred_counts[pred_index] - intersections
    )

    def match(cutoff: float) -> tuple[int, float]:
        # At IoU > 0.5, no object can have two qualifying partners.
        values = ious[ious > cutoff]
        return len(values), float(sum(values))

    tp, sum_iou = match(0.5)
    tp75, _ = match(0.75)
    fp = len(pred_ids) - tp
    fn = len(ref_ids) - tp
    denominator = tp + 0.5 * (fp + fn)
    return {
        "pq": sum_iou / denominator if denominator else 1.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "sum_iou": sum_iou,
        "detection_precision_50": tp / len(pred_ids)
        if len(pred_ids)
        else (1.0 if not len(ref_ids) else 0.0),
        "detection_precision_75": tp75 / len(pred_ids)
        if len(pred_ids)
        else (1.0 if not len(ref_ids) else 0.0),
    }


def morphology(
    labels: np.ndarray, spacing: tuple[float, float, float] | None
) -> list[dict[str, float | int | None]]:
    """Measure centroids and exact maximum center-to-center voxel diameter."""
    labels = np.asarray(labels)
    points = np.argwhere(labels > 0)
    if not len(points):
        return []
    ids = labels[tuple(points.T)]
    order = np.argsort(ids, kind="stable")
    points, ids = points[order], ids[order]
    unique_ids, starts = np.unique(ids, return_index=True)
    rows = []
    for label_id, start, stop in zip(
        unique_ids, starts, (*starts[1:], len(ids)), strict=True
    ):
        object_points = points[start:stop]
        physical = object_points * np.asarray(spacing) if spacing is not None else None
        centroid = (
            physical.mean(axis=0)
            if physical is not None
            else object_points.mean(axis=0)
        )
        rows.append(
            {
                "label_id": int(label_id),
                "centroid_z": float(centroid[0]),
                "centroid_y": float(centroid[1]),
                "centroid_x": float(centroid[2]),
                "volume_voxels": len(object_points),
                "volume_um3": float(len(object_points) * np.prod(spacing))
                if spacing is not None
                else None,
                "max_diameter_um": _diameter(physical)
                if physical is not None and len(object_points) > 1
                else (0.0 if physical is not None else None),
            }
        )
    return rows


def _diameter(points: np.ndarray) -> float:
    """Exact diameter with a hull shortcut and bounded distance blocks."""
    if len(points) < 2:
        return 0.0
    if len(points) > 4:
        with suppress(QhullError):
            points = points[ConvexHull(points).vertices]
    maximum = 0.0
    for start in range(0, len(points), 512):
        block = points[start : start + 512]
        for other in range(start, len(points), 512):
            maximum = max(
                maximum, float(cdist(block, points[other : other + 512]).max())
            )
    return maximum


def error_types(
    reference: np.ndarray,
    prediction: np.ndarray,
    *,
    cover: float = 0.3,
    phantom: float = 0.5,
    missed: float = 0.1,
) -> dict[str, int]:
    """Count the kinds of mistakes a prediction makes, from voxel overlaps.

    ``tp``, ``fp`` and ``fn`` use IoU matching above 0.5, as in ``instance_metrics``.
    The rest use overlap fractions:

    - ``merges``: predicted objects that cover at least ``cover`` of two or more
      reference nuclei.
    - ``splits``: reference nuclei that at least two predicted objects each
      cover by ``cover`` or more.
    - ``phantoms``: predicted objects with less than ``phantom`` of their volume
      inside any reference nucleus. A delete edit can fix these.
    - ``missed_entirely``: reference nuclei with less than ``missed`` of their
      volume inside any predicted object. A local edit cannot create these.
    """
    reference = np.asarray(reference)
    prediction = np.asarray(prediction)
    matched = instance_metrics(reference, prediction)
    ref_ids, ref_sizes = np.unique(reference[reference > 0], return_counts=True)
    pred_ids, pred_sizes = np.unique(prediction[prediction > 0], return_counts=True)
    both = (reference > 0) & (prediction > 0)
    pairs, overlaps = np.unique(
        np.stack((reference[both], prediction[both]), axis=1),
        axis=0,
        return_counts=True,
    )
    ref_index = np.searchsorted(ref_ids, pairs[:, 0])
    pred_index = np.searchsorted(pred_ids, pairs[:, 1])
    of_reference = overlaps / ref_sizes[ref_index]
    of_prediction = overlaps / pred_sizes[pred_index]
    covering = of_reference >= cover
    merges = int(
        np.sum(np.bincount(pred_index[covering], minlength=len(pred_ids)) >= 2)
    )
    splits = int(np.sum(np.bincount(ref_index[covering], minlength=len(ref_ids)) >= 2))
    inside = np.bincount(pred_index, weights=of_prediction, minlength=len(pred_ids))
    covered = np.bincount(ref_index, weights=of_reference, minlength=len(ref_ids))
    return {
        "tp": int(matched["tp"]),
        "fp": int(matched["fp"]),
        "fn": int(matched["fn"]),
        "merges": merges,
        "splits": splits,
        "phantoms": int(np.sum(inside < phantom)),
        "missed_entirely": int(np.sum(covered < missed)),
    }
