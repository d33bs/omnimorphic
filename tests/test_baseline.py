"""Regression tests for deterministic watershed seed selection."""

import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from omnimorphic.baseline import watershed_labels


def _reference(image: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    """Keep the original whole-volume component loop as a small-input oracle."""
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError("image must be ZYX")
    finite = image[np.isfinite(image)]
    if finite.size == 0 or float(finite.max()) <= float(finite.min()):
        return np.zeros(image.shape, dtype=np.uint32)
    threshold = float(finite.min()) + 0.5 * float(finite.max() - finite.min())
    mask = np.isfinite(image) & (image > threshold)
    components, _ = ndi.label(mask)
    distance = ndi.distance_transform_edt(mask, sampling=spacing)
    maximum = (distance == ndi.maximum_filter(distance, size=3)) & mask
    peaks, _ = ndi.label(maximum)
    seeds = np.zeros_like(components, dtype=np.int32)
    next_id = 1
    for component_id in range(1, int(components.max()) + 1):
        points = np.argwhere((components == component_id) & (peaks > 0))
        if not len(points):
            continue
        best = max(
            points,
            key=lambda p: (distance[tuple(p)], -int(p[0]), -int(p[1]), -int(p[2])),
        )
        seeds[tuple(best)] = next_id
        next_id += 1
    return watershed(-distance, seeds, mask=mask).astype(np.uint32)


@pytest.mark.parametrize("spacing", [(1.0, 1.0, 1.0), (2.0, 1.0, 0.5)])
def test_matches_reference_for_varied_components(
    spacing: tuple[float, float, float],
) -> None:
    rng = np.random.default_rng(43)
    cases = [
        np.zeros((5, 7, 9)),
        np.full((5, 7, 9), np.nan),
        rng.integers(0, 2, size=(8, 9, 10)).astype(float),
        rng.integers(0, 5, size=(8, 9, 10)).astype(float),
    ]
    tied = np.zeros((7, 9, 11))
    tied[1:6, 1:8, 1:10] = 1
    tied[3, 4, 5] = 0
    tied[0, 0, 0] = np.nan
    cases.append(tied)
    for image in cases:
        np.testing.assert_array_equal(
            watershed_labels(image, spacing), _reference(image, spacing)
        )


def test_many_components_moderate_volume() -> None:
    image = np.zeros((48, 64, 72), dtype=np.uint8)
    image[::3, ::3, ::3] = 1
    result = watershed_labels(image, (1.0, 1.0, 1.0))
    assert result.max() == np.count_nonzero(image)
    assert np.count_nonzero(result) == np.count_nonzero(image)
