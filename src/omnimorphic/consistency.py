"""Does image consistency alone pick the right edit?

Each candidate edit gets two numbers: the analytic renderer score (how well the
rendered shape matches the image) and the true local quality (PQ against the
reference). This module compares them, per edit type, with no gates. It is a
feasibility check on development and training frames, not a held-out result.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from .candidates import generate_candidates
from .metrics import instance_metrics
from .refine import refine_region
from .render import AnalyticRenderer

EDIT_TYPES = ("delete", "erode", "grow", "split", "merge")


@dataclass(frozen=True)
class Record:
    """One candidate: its renderer score and its true local PQ."""

    frame: str
    region_id: str
    hypothesis_id: str
    action: str
    score: float
    true_pq: float


def score_frame(
    frame: str,
    baseline: np.ndarray,
    reference: np.ndarray,
    image: np.ndarray,
    spacing: tuple[float, float, float],
    renderer: AnalyticRenderer,
    *,
    max_roi_voxels: int = 8_000_000,
) -> list[Record]:
    """Score every candidate of one frame, with no gates.

    ``image`` is the normalized frame. The reference is used only to measure
    true quality, never to choose or fit anything.
    """
    records = []
    for region in generate_candidates(baseline, spacing, max_roi_voxels=max_roi_voxels):
        scores, _ = refine_region(region, image[region.roi], spacing, renderer)
        local_reference = reference[region.roi]
        for candidate in region.candidates:
            quality = instance_metrics(local_reference, candidate.labels)["pq"]
            records.append(
                Record(
                    frame,
                    region.region_id,
                    candidate.hypothesis_id,
                    candidate.action,
                    float(scores[candidate.hypothesis_id]),
                    float(quality),
                )
            )
    return records


def _regions(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record.frame, record.region_id)].append(record)
    return grouped.values()


def _judge(edit_pq: float, keep_pq: float, tolerance: float) -> str:
    """Compare an edit with keep on true quality."""
    difference = edit_pq - keep_pq
    if difference > tolerance:
        return "beats"
    if difference < -tolerance:
        return "loses"
    return "ties"


def _one_type(regions, action: str, tolerance: float, min_informative: int) -> dict:
    counts: dict[str, int] = dict.fromkeys(
        ("regions", "informative", "edit_chosen", "kept", "missed"), 0
    )
    outcome: dict[str, int] = dict.fromkeys(("beats", "ties", "loses"), 0)
    chance: dict[str, float] = dict.fromkeys(("beats", "ties", "loses"), 0.0)
    # Mean change in local PQ over informative regions, against keeping everything.
    gain = {"scorer": 0.0, "oracle": 0.0, "chance": 0.0}
    for rows in regions:
        keep = next(r for r in rows if r.action == "keep")
        edits = [r for r in rows if r.action == action]
        if not edits:
            continue
        counts["regions"] += 1
        # Only keep and this edit type compete, so types do not hide each other.
        pool = [keep, *edits]
        qualities = [r.true_pq for r in pool]
        if max(qualities) - min(qualities) <= tolerance:
            continue
        counts["informative"] += 1
        for edit in edits:
            kind = _judge(edit.true_pq, keep.true_pq, tolerance)
            chance[kind] += 1 / len(edits)
        gain["oracle"] += max(0.0, max(e.true_pq for e in edits) - keep.true_pq)
        gain["chance"] += float(np.mean([e.true_pq - keep.true_pq for e in edits]))
        best = sorted(pool, key=lambda r: (-r.score, r.hypothesis_id))[0]
        if best.action == "keep":
            counts["kept"] += 1
            if any(e.true_pq - keep.true_pq > tolerance for e in edits):
                counts["missed"] += 1
            continue
        counts["edit_chosen"] += 1
        outcome[_judge(best.true_pq, keep.true_pq, tolerance)] += 1
        gain["scorer"] += best.true_pq - keep.true_pq
    informative = counts["informative"]
    if informative < min_informative:
        status = "underpowered"
    elif outcome["beats"] > outcome["loses"]:
        status = "signal"
    else:
        status = "no_signal"

    def per_region(value: float) -> float | None:
        return value / informative if informative else None

    return {
        **counts,
        "correct_keeps": counts["kept"] - counts["missed"],
        **outcome,
        **{f"chance_{kind}": per_region(value) for kind, value in chance.items()},
        "mean_gain": per_region(gain["scorer"]),
        "oracle_gain": per_region(gain["oracle"]),
        "chance_gain": per_region(gain["chance"]),
        # True when picking an edit at random would also pass the rule above.
        "random_would_pass": (
            chance["beats"] > chance["loses"] if informative else None
        ),
        "status": status,
    }


def _rank_correlation(regions) -> dict:
    """Spearman correlation of score and true PQ inside each region."""
    values = []
    for rows in regions:
        scores = [r.score for r in rows]
        truths = [r.true_pq for r in rows]
        if len(rows) < 3 or len(set(scores)) < 2 or len(set(truths)) < 2:
            continue
        values.append(float(spearmanr(scores, truths).statistic))
    return {
        "regions": len(values),
        "mean": float(np.mean(values)) if values else None,
        "median": float(np.median(values)) if values else None,
    }


def summarize(
    records: list[Record], *, tolerance: float = 0.01, min_informative: int = 10
) -> dict:
    """Per edit type: how often the top-scored option beats, ties or loses to keep.

    A region is informative for an edit type when keep and that type's
    candidates differ in true PQ by more than ``tolerance``. Only informative
    regions are judged. An edit type has signal when it has at least
    ``min_informative`` such regions and its top-scored edit beats keep more
    often than it loses. The rank correlation covers every region with at least
    three candidates and some spread in both score and true PQ.
    """
    regions = list(_regions(records))
    return {
        "tolerance": tolerance,
        "min_informative": min_informative,
        "regions": len(regions),
        "candidates": len(records),
        "by_action": {
            action: _one_type(regions, action, tolerance, min_informative)
            for action in EDIT_TYPES
        },
        "rank_correlation": _rank_correlation(regions),
    }


RENDERERS = ("default", "fit_to_baseline")


@dataclass(frozen=True)
class Frame:
    """One frame to check. ``image`` is normalized; labels are ZYX integers."""

    frame_id: str
    group: str
    image: np.ndarray
    baseline: np.ndarray
    reference: np.ndarray
    spacing: tuple[float, float, float]
    baseline_source: str


def _renderer(kind: str, frame: Frame) -> AnalyticRenderer:
    renderer = AnalyticRenderer()
    if kind == "fit_to_baseline":
        # Only the image and the baseline are used, never the reference.
        renderer.fit(frame.baseline, frame.image, frame.spacing)
    return renderer


def analyze(
    frames: Iterable[Frame],
    *,
    tolerances: tuple[float, ...] = (0.01, 0.001),
    min_informative: int = 10,
) -> dict:
    """Score every frame with each renderer variant and summarize the records.

    Frames are consumed one at a time, so large volumes need not be held together.
    """
    describe = []
    records: dict[str, list[tuple[str, Record]]] = {kind: [] for kind in RENDERERS}
    fitted: dict[str, dict] = {"fit_to_baseline": {}}
    for frame in frames:
        count = 0
        for kind in RENDERERS:
            renderer = _renderer(kind, frame)
            rows = score_frame(
                frame.frame_id,
                frame.baseline,
                frame.reference,
                frame.image,
                frame.spacing,
                renderer,
            )
            records[kind] += [(frame.group, row) for row in rows]
            count = len(rows)
            if kind in fitted:
                fitted[kind][frame.frame_id] = {
                    "foreground": renderer.foreground,
                    "background": renderer.background,
                }
        describe.append(
            {
                "frame": frame.frame_id,
                "group": frame.group,
                "baseline_source": frame.baseline_source,
                "reference_nuclei": int(
                    np.unique(frame.reference[frame.reference > 0]).size
                ),
                "baseline_objects": int(
                    np.unique(frame.baseline[frame.baseline > 0]).size
                ),
                "candidates": count,
            }
        )
    groups = sorted({group for kind in RENDERERS for group, _ in records[kind]})
    default = AnalyticRenderer()
    result = {}
    for kind in RENDERERS:
        summaries = {}
        for tolerance in tolerances:
            by_group = {"all": [row for _, row in records[kind]]}
            for group in groups:
                by_group[group] = [row for g, row in records[kind] if g == group]
            summaries[str(tolerance)] = {
                name: summarize(
                    rows, tolerance=tolerance, min_informative=min_informative
                )
                for name, rows in by_group.items()
            }
        entry = {"summaries": summaries}
        if kind == "default":
            entry["settings"] = {
                "foreground": default.foreground,
                "background": default.background,
                "sigma_um": default.sigma_um,
            }
        else:
            entry["fitted"] = fitted[kind]
        result[kind] = entry
    return {"frames": describe, "renderers": result}
