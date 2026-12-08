"""Bounded local instance hypotheses."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed


@dataclass(eq=False, frozen=True)
class Candidate:
    hypothesis_id: str
    action: str
    labels: np.ndarray


@dataclass(eq=False, frozen=True)
class Region:
    region_id: str
    roi: tuple[slice, slice, slice]
    candidates: tuple[Candidate, ...]


def _roi(
    points: np.ndarray, shape: tuple[int, ...], halo: int | tuple[int, int, int] = 2
) -> tuple[slice, slice, slice]:
    halos = (halo,) * 3 if isinstance(halo, int) else tuple(halo)
    return tuple(
        slice(
            max(0, int(points[:, axis].min()) - halos[axis]),
            min(shape[axis], int(points[:, axis].max()) + halos[axis] + 1),
        )
        for axis in range(3)
    )


def generate_candidates(
    labels: np.ndarray,
    spacing: tuple[float, float, float],
    *,
    max_roi_voxels: int = 8_000_000,
    halo: int | tuple[int, int, int] = 2,
    boundary_offsets_um: tuple[float, ...] = (),
) -> tuple[Region, ...]:
    """Propose local edits; omit regions whose halo ROI exceeds max_roi_voxels.

    ``halo`` is the margin around each object, in voxels, per axis. When
    ``boundary_offsets_um`` is given, each object also gets a ``trim`` and an
    ``extend`` candidate per distance, which move the whole boundary by that many
    micrometers (not voxels). Trims only remove voxels; extensions only take
    background, never another object's voxels.
    """
    labels = np.asarray(labels, dtype=np.uint32)
    if max_roi_voxels < 1:
        raise ValueError("max_roi_voxels must be positive")
    regions = []
    points = np.argwhere(labels)
    if not len(points):
        return ()
    ids = labels[tuple(points.T)]
    order = np.argsort(ids, kind="stable")
    points, ids = points[order], ids[order]
    unique_ids, starts = np.unique(ids, return_index=True)
    bounds = {
        int(label_id): (points[start:stop].min(axis=0), points[start:stop].max(axis=0))
        for label_id, start, stop in zip(
            unique_ids, starts, (*starts[1:], len(ids)), strict=True
        )
    }
    used = set(bounds)
    next_id = int(unique_ids[-1]) + 1

    def roi_for(label_ids: tuple[int, ...]) -> tuple[slice, slice, slice]:
        corners = np.array(
            [corner for label_id in label_ids for corner in bounds[label_id]]
        )
        return _roi(corners, labels.shape, halo)

    def fits(roi: tuple[slice, slice, slice]) -> bool:
        return int(np.prod([part.stop - part.start for part in roi])) <= max_roi_voxels

    for label_id in bounds:
        roi = roi_for((label_id,))
        if not fits(roi):
            continue
        local = labels[roi]
        candidates = [Candidate(f"r{label_id}:keep", "keep", local.copy())]
        mask = local == label_id
        distance = ndi.distance_transform_edt(mask, sampling=spacing)
        maxima = (distance == ndi.maximum_filter(distance, size=3)) & mask
        peak_labels, peak_count = ndi.label(maxima)
        peaks = []
        for peak_id in range(1, peak_count + 1):
            points = np.argwhere(peak_labels == peak_id)
            best = max(
                points,
                key=lambda p: (distance[tuple(p)], -int(p[0]), -int(p[1]), -int(p[2])),
            )
            peaks.append((float(distance[tuple(best)]), tuple(int(v) for v in best)))
        peaks.sort(key=lambda item: (-item[0], item[1]))
        if len(peaks) > 1 and peaks[1][0] >= 0.5 * peaks[0][0]:
            markers = np.zeros(local.shape, dtype=np.int32)
            for index, (_, point) in enumerate(peaks[:2], 1):
                markers[point] = index
            parts = watershed(-distance, markers, mask=mask)
            edited = local.copy()
            if next_id > np.iinfo(np.uint32).max:
                next_id = 1
            while next_id in used:
                next_id += 1
            edited[parts == 2] = next_id
            used.add(next_id)
            candidates.append(Candidate(f"r{label_id}:split", "split", edited))
            next_id += 1
        dilated = ndi.binary_dilation(mask, iterations=2)
        removed = local.copy()
        removed[mask] = 0
        candidates.insert(1, Candidate(f"r{label_id}:delete", "delete", removed))
        # Bounded boundary edits: extend the caps along one axis at a time, or
        # trim a one-voxel shell. Per-axis grows keep the anisotropic spacing honest.
        for axis, name in enumerate("zyx"):
            grown = local.copy()
            caps = np.zeros_like(mask)
            for shift in (1, -1):
                padded = np.zeros_like(mask)
                source = [slice(None)] * 3
                target = [slice(None)] * 3
                if shift == 1:
                    target[axis], source[axis] = slice(1, None), slice(0, -1)
                else:
                    target[axis], source[axis] = slice(0, -1), slice(1, None)
                padded[tuple(target)] = mask[tuple(source)]
                caps |= padded
            expanded = caps & np.logical_not(mask) & (local == 0)
            grown[expanded] = label_id
            if np.any(expanded):
                candidates.insert(
                    1, Candidate(f"r{label_id}:grow-{name}", "grow", grown)
                )
        trimmed = local.copy()
        trimmed[mask & ~ndi.binary_erosion(mask, iterations=1)] = 0
        candidates.insert(1, Candidate(f"r{label_id}:erode", "erode", trimmed))
        neighbors = sorted(
            int(x) for x in np.unique(local[dilated]) if x and x != label_id
        )
        for neighbor in neighbors[:3]:
            if neighbor < label_id:
                continue
            merge_roi = roi_for((label_id, neighbor))
            if not fits(merge_roi):
                continue
            merged = labels[merge_roi].copy()
            merged[merged == neighbor] = label_id
            regions.append(
                Region(
                    f"r{label_id}-r{neighbor}",
                    merge_roi,
                    (
                        Candidate(
                            f"r{label_id}-r{neighbor}:keep",
                            "keep",
                            labels[merge_roi].copy(),
                        ),
                        Candidate(f"r{label_id}-r{neighbor}:merge", "merge", merged),
                    ),
                )
            )
        if boundary_offsets_um:
            signed = distance - ndi.distance_transform_edt(~mask, sampling=spacing)
            keep_mask = mask
            seen: set[tuple[str, bytes]] = set()
            for offset in sorted(set(boundary_offsets_um)):
                if offset <= 0:
                    raise ValueError("boundary offsets must be positive distances")
                for action, moved in (
                    ("trim", signed >= offset),
                    ("extend", (signed >= -offset) & ((local == 0) | mask)),
                ):
                    if not moved.any() or np.array_equal(moved, keep_mask):
                        continue
                    # Offsets that move the same voxels would tie and force an abstain.
                    key = (action, moved.tobytes())
                    if key in seen:
                        continue
                    seen.add(key)
                    edited = local.copy()
                    edited[mask] = 0
                    edited[moved] = label_id
                    candidates.append(
                        Candidate(f"r{label_id}:{action}-{offset}", action, edited)
                    )
        regions.append(Region(f"r{label_id}", roi, tuple(candidates)))
    return tuple(regions)
