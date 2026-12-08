"""Local analytic scoring and conflict-aware edit selection."""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .candidates import Region
from .render import AnalyticRenderer

# Boundary moves are sized in micrometers, against an image blur of about one
# micrometer. The margin keeps three blur widths of context around the largest move.
BOUNDARY_OFFSETS_UM = (0.5, 1.0, 1.5, 2.0)
BOUNDARY_HALO = (2, 24, 24)
# An object whose brightness differs from its surroundings by less than this
# fraction of the image's 1st-to-99th percentile range gives no usable edge.
MIN_CONTRAST = 0.02


@dataclass
class Selection:
    labels: np.ndarray
    chosen: dict[str, str]
    decisions: dict[str, str]
    review_regions: set[str]


def refine_region(
    region: Region,
    observed_ROI: np.ndarray,
    spacing: tuple[float, float, float],
    renderer: AnalyticRenderer | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Score each candidate by negative mean absolute reconstruction error."""
    renderer = renderer or AnalyticRenderer()
    residuals = {
        candidate.hypothesis_id: float(
            np.mean(np.abs(renderer(candidate.labels, spacing) - observed_ROI))
        )
        for candidate in region.candidates
    }
    return {key: -value for key, value in residuals.items()}, residuals


def local_evidence(
    region: Region,
    observed: np.ndarray,
    render: Callable[[np.ndarray], np.ndarray],
    halo: int = 2,
) -> dict[str, float]:
    """Score each candidate by how much better it explains the image where it edits.

    The score is the mean drop in absolute residual against the keep option,
    over the edited voxels plus a small halo. Keep scores 0 and a candidate that
    changes nothing scores 0. Positive means the candidate fits the image better
    than the baseline does there. Unlike a whole-patch mean, a small edit is not
    diluted by the rest of the patch.
    """
    keep = region.candidates[0]
    keep_residual = np.abs(render(keep.labels) - observed)
    scores = {keep.hypothesis_id: 0.0}
    for candidate in region.candidates[1:]:
        change = candidate.labels != keep.labels
        if not change.any():
            scores[candidate.hypothesis_id] = 0.0
            continue
        zone = ndi.binary_dilation(change, iterations=halo)
        residual = np.abs(render(candidate.labels) - observed)
        scores[candidate.hypothesis_id] = float(
            (keep_residual[zone] - residual[zone]).mean()
        )
    return scores


def boundary_evidence(
    region: Region,
    observed: np.ndarray,
    spacing: tuple[float, float, float],
    renderer: AnalyticRenderer | None = None,
    *,
    unclipped: np.ndarray | None = None,
    intensity_range: float = 1.0,
) -> dict[str, float]:
    """Whole-patch evidence for every edit, plus a brightness-free test of boundary moves.

    Every candidate except ``trim`` and ``extend`` gets the same score as
    ``refine_region``, so deletes and the other edits are judged exactly as before.
    A boundary move is judged on an image rescaled so that this object's own
    interior reads 1 and the nearby background reads 0. Its score is the keep
    option's score plus how much less the rescaled image disagrees with the
    render when the boundary is moved. Objects differ in brightness, so a single
    global brightness would otherwise count dimness as a boundary error.

    ``observed`` is the image the renderer was fitted to, which is usually clipped
    at a percentile. Clipping flattens bright objects and moves their apparent
    edge outward, so boundary moves are judged on ``unclipped`` when it is given.
    ``intensity_range`` is the span that ``MIN_CONTRAST`` is a fraction of, in the
    units of whichever image is used for the boundary test.
    """
    renderer = renderer or AnalyticRenderer()
    scores, _ = refine_region(region, observed, spacing, renderer)
    keep = region.candidates[0]
    moves = [c for c in region.candidates if c.action in ("trim", "extend")]
    label = re.fullmatch(r"r(\d+)", region.region_id)
    if not moves or label is None:
        return scores
    edge_image = observed if unclipped is None else unclipped
    mask = keep.labels == int(label.group(1))
    signed = ndi.distance_transform_edt(mask, sampling=spacing) - (
        ndi.distance_transform_edt(~mask, sampling=spacing)
    )
    background = keep.labels == 0
    inner = mask & (signed >= 2.0)
    ring = background & (signed <= -3.0) & (signed >= -6.0)
    if inner.sum() < 50 or ring.sum() < 50:
        inner = mask & (signed >= 1.0)
        ring = background & (signed <= -2.0)
    if not inner.any() or not ring.any():
        gaps = dict.fromkeys((c.hypothesis_id for c in moves), 0.0)
    else:
        foreground = float(edge_image[inner].mean())
        floor = float(np.median(edge_image[ring]))
        if foreground - floor < MIN_CONTRAST * intensity_range:
            gaps = dict.fromkeys((c.hypothesis_id for c in moves), 0.0)
        else:
            scaled = np.clip((edge_image - floor) / (foreground - floor), 0, 1.5)
            unit = AnalyticRenderer(
                sigma_um=renderer.sigma_um,
                foreground=1.0,
                background=0.0,
                interface_attenuation=renderer.interface_attenuation,
            )

            def residual(labels: np.ndarray) -> float:
                return float(np.mean(np.abs(unit(labels, spacing) - scaled)))

            before = residual(keep.labels)
            gaps = {c.hypothesis_id: before - residual(c.labels) for c in moves}
    for identifier, gap in gaps.items():
        scores[identifier] = scores[keep.hypothesis_id] + gap
    return scores


def select_candidates(
    labels: np.ndarray,
    regions: tuple[Region, ...],
    scores: Mapping[str, float],
    *,
    threshold: float,
    ambiguity_margin: float,
    action_bias: Mapping[str, float] | None = None,
) -> Selection:
    """Accept clear improvements without overlapping edits or shared baseline IDs.

    ``action_bias`` adds one offset per action type to every candidate of that
    type before ranking and gating, which calibrates scores across action types.
    The keep option is never shifted.
    """
    bias = dict(action_bias or {})
    if "keep" in bias or any(not np.isfinite(v) for v in bias.values()):
        raise ValueError("action_bias must be finite and cannot shift keep")
    if bias:
        scores = {
            c.hypothesis_id: scores[c.hypothesis_id] + bias.get(c.action, 0.0)
            for region in regions
            for c in region.candidates
        }
    output = np.asarray(labels, dtype=np.uint32).copy()
    chosen = {}
    decisions = {}
    review = set()
    proposals = []
    for region in regions:
        keep = region.candidates[0]
        if keep.action != "keep":
            raise ValueError("first candidate must keep baseline")
        if any(not np.isfinite(scores[c.hypothesis_id]) for c in region.candidates):
            raise ValueError("candidate scores must be finite")
        ranked = sorted(
            region.candidates,
            key=lambda candidate: (
                -scores[candidate.hypothesis_id],
                candidate.hypothesis_id,
            ),
        )
        best = ranked[0]
        chosen[region.region_id] = keep.hypothesis_id
        decisions[keep.hypothesis_id] = "kept"
        if best.action == "keep":
            for candidate in region.candidates[1:]:
                tied = (
                    scores[keep.hypothesis_id] - scores[candidate.hypothesis_id]
                    <= ambiguity_margin
                )
                decisions[candidate.hypothesis_id] = (
                    "abstained" if tied else "lower_score"
                )
                if tied:
                    review.add(region.region_id)
            continue
        improvement = scores[best.hypothesis_id] - scores[keep.hypothesis_id]
        runner_up = scores[ranked[1].hypothesis_id] if len(ranked) > 1 else -np.inf
        if (
            improvement <= threshold
            or scores[best.hypothesis_id] - runner_up <= ambiguity_margin
        ):
            review.add(region.region_id)
            decisions[best.hypothesis_id] = "abstained"
            continue
        change = best.labels != keep.labels
        if not np.any(change):
            decisions[best.hypothesis_id] = "no_change"
            continue
        baseline_ids = {int(v) for v in np.unique(keep.labels[change]) if v}
        # A merge also touches the destination object, even though its own voxels stay unchanged.
        if best.action == "merge":
            baseline_ids.update(int(v) for v in np.unique(best.labels[change]) if v)
        # A grow changes only background voxels; its target object is whatever
        # touches the filled area, so growing next to another object stays conflict-safe.
        if not baseline_ids:
            touched = ndi.binary_dilation(change, iterations=1)
            baseline_ids = {int(v) for v in np.unique(keep.labels[touched]) if v}
        proposals.append((improvement, region, best, change, baseline_ids))
    proposals.sort(key=lambda item: (-item[0], item[1].region_id))
    occupied = np.zeros(output.shape, dtype=bool)
    used_ids = set()
    for _, region, candidate, change, baseline_ids in proposals:
        view = occupied[region.roi]
        if np.any(view & change) or used_ids & baseline_ids:
            decisions[candidate.hypothesis_id] = "conflict"
            review.add(region.region_id)
            continue
        current = output[region.roi]
        current[change] = candidate.labels[change]
        view[change] = True
        used_ids.update(baseline_ids)
        chosen[region.region_id] = candidate.hypothesis_id
        decisions[candidate.hypothesis_id] = "accepted"
    return Selection(output, chosen, decisions, review)
