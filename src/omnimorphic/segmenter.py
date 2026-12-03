"""Resampling, training targets, and instance extraction for the 3D segmenter.

This is the numpy side of the segmenter: no torch. A network predicts a
foreground probability and a per-object normalized distance map on an image that
is downsampled in xy. Instances come from a seeded watershed on that distance
map. The same functions prepare training targets and map labels back to full
resolution, so the baseline can be scored against the full-resolution reference.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

DOWNSAMPLE = 4  # xy factor between the stored volume and the network


def downsample_image(raw: np.ndarray, factor: int = DOWNSAMPLE) -> np.ndarray:
    """Average ``factor`` by ``factor`` xy blocks; z is kept. A partial edge block is dropped."""
    raw = np.asarray(raw)
    z, y, x = raw.shape
    y4, x4 = y // factor, x // factor
    cropped = raw[:, : y4 * factor, : x4 * factor].astype(np.float32)
    blocks = cropped.reshape(z, y4, factor, x4, factor)
    return blocks.mean(axis=(2, 4), dtype=np.float32)


def downsample_labels(labels: np.ndarray, factor: int = DOWNSAMPLE) -> np.ndarray:
    """Sample the voxel nearest the centre of each block, so no label is invented."""
    labels = np.asarray(labels)
    _, y, x = labels.shape
    offset = factor // 2
    return np.ascontiguousarray(
        labels[:, offset::factor, offset::factor][:, : y // factor, : x // factor]
    )


def upsample_labels(
    low: np.ndarray, shape: tuple[int, int, int], factor: int = DOWNSAMPLE
) -> np.ndarray:
    """Repeat each label over its block and pad or crop to the original shape."""
    full = np.repeat(np.repeat(np.asarray(low), factor, axis=1), factor, axis=2)
    pad = [(0, max(0, shape[i] - full.shape[i])) for i in range(3)]
    full = np.pad(full, pad, mode="edge")
    return np.ascontiguousarray(full[: shape[0], : shape[1], : shape[2]]).astype(
        np.uint32
    )


def distance_targets(
    labels: np.ndarray, spacing: tuple[float, float, float]
) -> np.ndarray:
    """Distance to the object edge in micrometers, scaled to 1 at each object's peak.

    Scaling per object keeps small and large nuclei on the same footing and makes
    the contact between touching objects a valley, which seeds a watershed.
    """
    labels = np.asarray(labels)
    target = np.zeros(labels.shape, dtype=np.float32)
    for label_id, box in enumerate(ndi.find_objects(labels.astype(np.int64)), 1):
        if box is None:
            continue
        grown = tuple(
            slice(max(0, s.start - 1), min(n, s.stop + 1))
            for s, n in zip(box, labels.shape, strict=True)
        )
        mask = labels[grown] == label_id
        distance = np.asarray(ndi.distance_transform_edt(mask, sampling=spacing))
        peak = float(distance.max())
        if peak > 0:
            region = target[grown]
            region[mask] = (distance[mask] / peak).astype(np.float32)
    return target


def instances_from_prediction(
    foreground: np.ndarray,
    distance: np.ndarray,
    spacing: tuple[float, float, float],
    *,
    threshold: float = 0.5,
    seed_threshold: float = 0.3,
    peak_height: float = 0.15,
    smooth_sigma: tuple[float, float, float] = (0.5, 1.0, 1.0),
    min_voxels: int = 40,
) -> np.ndarray:
    """Seeded watershed on the predicted distance map, inside the predicted foreground.

    Seeds are distance peaks that rise at least ``peak_height`` above their
    surroundings. A foreground region with no seed still gets one object, so a
    weak distance map cannot erase a nucleus. ``spacing`` is accepted so callers
    state the grid, and it is not otherwise used here.
    """
    del spacing
    mask = np.asarray(foreground) > threshold
    smooth = ndi.gaussian_filter(np.asarray(distance, dtype=np.float32), smooth_sigma)
    smooth = np.where(mask, smooth, 0.0).astype(np.float32)
    peaks = h_maxima(smooth, peak_height) & mask & (smooth >= seed_threshold)
    markers, count = ndi.label(peaks)
    components, n_components = ndi.label(mask)
    seeded = set(np.unique(components[markers > 0]).tolist())
    for component in range(1, n_components + 1):
        if component in seeded:
            continue
        inside = components == component
        count += 1
        markers[
            np.unravel_index(np.argmax(np.where(inside, smooth, -1.0)), mask.shape)
        ] = count
    labels = watershed(-smooth, markers, mask=mask)
    sizes = np.bincount(labels.ravel(), minlength=labels.max() + 1)
    keep = sizes >= min_voxels
    keep[0] = False
    order = np.cumsum(keep, dtype=np.uint32)
    return np.where(keep[labels], order[labels], 0).astype(np.uint32)
