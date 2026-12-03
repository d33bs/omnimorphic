"""Provisional-group evaluation for the segmenter baseline pilot."""

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .candidates import generate_candidates
from .consistency import Record, summarize
from .metrics import error_types, instance_metrics
from .refine import refine_region, select_candidates
from .render import AnalyticRenderer


def require_segmenter_sunk_cuda() -> None:
    """Keep the segmenter pilot within its approved SUNK allocations."""
    nodes = {"b300-135-019", "b300-137-137"}
    if not os.getenv("SLURM_JOB_ID") or os.getenv("SLURMD_NODENAME") not in nodes:
        raise RuntimeError("CUDA requires a Slurm allocation on an approved B300 node")


def pilot_rows(path: Path) -> list[dict]:
    """Read a fixed pilot split and reject frame reuse or group overlap."""
    rows = json.loads(path.read_text())["rows"]
    frames = set()
    groups = {"train": set(), "evaluation": set()}
    for row in rows:
        frame, group, split = (row[key] for key in ("frame", "group", "split"))
        if not re.fullmatch(r"[A-Za-z0-9]+_[0-9]+", frame) or frame in frames:
            raise ValueError(f"invalid or repeated frame: {frame!r}")
        if split not in groups or not group:
            raise ValueError(f"invalid split or group: {split!r}, {group!r}")
        frames.add(frame)
        groups[split].add(group)
    if not all(groups.values()):
        raise ValueError("pilot requires training and evaluation rows")
    if groups["train"] & groups["evaluation"]:
        raise ValueError("train and evaluation share a group")
    return rows


def measures(reference: np.ndarray, labels: np.ndarray) -> dict:
    """Measure whole-volume PQ and count distinct failure modes."""
    return {
        "pq": float(instance_metrics(reference, labels)["pq"]),
        "objects": int(np.unique(labels[labels > 0]).size),
        **error_types(reference, labels),
    }


def evaluate(
    frame: str,
    baseline: np.ndarray,
    reference: np.ndarray,
    image: np.ndarray,
    spacing: tuple[float, float, float],
) -> tuple[dict, np.ndarray]:
    """Apply the same local-PQ oracle as E5 and measure the resulting volume.

    The analytic scorer is evaluated separately, with no gates, using an
    intensity fit that never sees the reference labels.
    """
    renderer = AnalyticRenderer().fit(baseline, image, spacing)
    regions = generate_candidates(baseline, spacing)
    quality = {}
    records = []
    for region in regions:
        scores, _ = refine_region(region, image[region.roi], spacing, renderer)
        for candidate in region.candidates:
            key = candidate.hypothesis_id
            quality[key] = float(
                instance_metrics(reference[region.roi], candidate.labels)["pq"]
            )
            records.append(
                Record(
                    frame,
                    region.region_id,
                    key,
                    candidate.action,
                    scores[key],
                    quality[key],
                )
            )
    oracle = select_candidates(
        baseline, regions, quality, threshold=0, ambiguity_margin=0
    )
    before = measures(reference, baseline)
    after = measures(reference, oracle.labels)
    return {
        "baseline": before,
        "oracle": after,
        "oracle_gain": after["pq"] - before["pq"],
        "oracle_accepted": sum(
            decision == "accepted" for decision in oracle.decisions.values()
        ),
        "image_consistency": summarize(records),
    }, oracle.labels


def summarize_groups(rows: list[dict]) -> dict:
    """Average frames within inferred groups, then give each group equal weight."""
    by_group: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row["oracle_gain"])
    groups = {
        group: {"frames": len(values), "mean_oracle_gain": mean(values)}
        for group, values in sorted(by_group.items())
    }
    gain = mean(group["mean_oracle_gain"] for group in groups.values())
    return {
        "groups": groups,
        "mean_oracle_gain": gain,
        "headroom": "low" if gain < 0.02 else "marginal" if gain <= 0.05 else "high",
    }
