"""Deterministic threshold and watershed baseline."""

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed


def watershed_labels(
    image: np.ndarray, spacing: tuple[float, float, float]
) -> np.ndarray:
    """Segment bright foreground with physical-distance watershed seeds."""
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError("image must be ZYX")
    finite = image[np.isfinite(image)]
    if finite.size == 0 or float(finite.max()) <= float(finite.min()):
        return np.zeros(image.shape, dtype=np.uint32)
    threshold = float(finite.min()) + 0.5 * float(finite.max() - finite.min())
    mask = np.isfinite(image) & (image > threshold)
    components, component_count = ndi.label(mask)
    distance = ndi.distance_transform_edt(mask, sampling=spacing)
    maximum = (distance == ndi.maximum_filter(distance, size=3)) & mask
    peak_indices = np.flatnonzero(maximum)
    peak_components = components.ravel()[peak_indices]
    peak_distances = distance.ravel()[peak_indices]
    strongest = np.full(component_count + 1, -np.inf)
    np.maximum.at(strongest, peak_components, peak_distances)
    strongest_indices = np.full(component_count + 1, mask.size, dtype=np.intp)
    strongest_peaks = peak_distances == strongest[peak_components]
    np.minimum.at(
        strongest_indices,
        peak_components[strongest_peaks],
        peak_indices[strongest_peaks],
    )
    seeds = np.zeros_like(components, dtype=np.int32)
    seeded = strongest_indices[1:] < mask.size
    seeds.ravel()[strongest_indices[1:][seeded]] = np.arange(
        1, np.count_nonzero(seeded) + 1, dtype=np.int32
    )
    return watershed(-distance, seeds, mask=mask).astype(np.uint32)
