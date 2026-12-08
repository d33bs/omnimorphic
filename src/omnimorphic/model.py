"""Single-volume, single-pass Omnimorphic inference."""

import hashlib
import math
import os
import platform
import time
import uuid
import warnings
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from .baseline import watershed_labels
from .calibrate import validate_action_bias
from .candidates import generate_candidates
from .data import array_checksum, prepare_image, prepare_labels
from .io import HYPOTHESES, LINEAGE, OBJECTS, SENSITIVITY, Result
from .metrics import morphology
from .refine import (
    BOUNDARY_HALO,
    BOUNDARY_OFFSETS_UM,
    boundary_evidence,
    local_evidence,
    select_candidates,
)
from .render import AnalyticRenderer

if TYPE_CHECKING:
    from .learning import LearnedBundle


def _version() -> str | None:
    try:
        return version("omnimorphic")
    except PackageNotFoundError:
        return None


def _bundle_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    for item in sorted(path.rglob("*")):
        if item.is_file() and item.suffix in {".json", ".safetensors"}:
            digest.update(item.relative_to(path).as_posix().encode() + b"\0")
            with item.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _lineage(before, after, image_id, object_regions):
    mask = (before != 0) | (after != 0)
    packed = (before[mask].astype(np.uint64) << 32) | after[mask]
    pairs, count = np.unique(packed, return_counts=True)
    edges = []
    old_seen = set()
    new_seen = set()
    for pair, voxels in zip(pairs.tolist(), count.tolist(), strict=True):
        old, new = pair >> 32, pair & 0xFFFFFFFF
        if not (old and new):
            continue
        old_seen.add(old)
        new_seen.add(new)
        region, action = object_regions.get(new, (None, "keep"))
        edges.append((old, new, action, region, voxels))
    for old in sorted(set(np.unique(before).tolist()) - old_seen - {0}):
        edges.append((old, None, "deleted", None, 0))
    for new in sorted(set(np.unique(after).tolist()) - new_seen - {0}):
        edges.append((None, new, "created", object_regions.get(new, (None,))[0], 0))
    return pa.Table.from_pylist(
        [dict(zip(LINEAGE.names, (image_id, *row), strict=True)) for row in edges],
        schema=LINEAGE,
    )


def _summary(labels, spacing):
    objects = morphology(labels, spacing)
    volumes = [row["volume_voxels"] for row in objects]
    diameters = [
        row["max_diameter_um"] for row in objects if row["max_diameter_um"] is not None
    ]
    return {
        "object_count": len(objects),
        "foreground_voxels": sum(volumes),
        "min_volume_voxels": min(volumes, default=None),
        "max_volume_voxels": max(volumes, default=None),
        "max_diameter_um": max(diameters, default=None),
    }


def _range_row(image_id, region, review, summaries, spacing):
    counts = [row["object_count"] for row in summaries]
    voxels = [row["foreground_voxels"] for row in summaries]
    diameters = [
        row["max_diameter_um"]
        for row in summaries
        if row["max_diameter_um"] is not None
    ]
    volume_per_voxel = None if spacing is None else math.prod(spacing)
    return {
        "image_id": image_id,
        "region_id": region.region_id,
        "review_flag": review,
        "candidate_count": len(summaries),
        "min_count": min(counts),
        "max_count": max(counts),
        "min_foreground_voxels": min(voxels),
        "max_foreground_voxels": max(voxels),
        "min_foreground_um3": None
        if volume_per_voxel is None
        else volume_per_voxel * min(voxels),
        "max_foreground_um3": None
        if volume_per_voxel is None
        else volume_per_voxel * max(voxels),
        "min_max_diameter_um": min(diameters, default=None),
        "max_max_diameter_um": max(diameters, default=None),
    }


def _titles(candidates: Iterable) -> list[str]:
    return [candidate.hypothesis_id for candidate in candidates]


def _collect(image_id, regions, selection, scores, residuals, spacing):
    alternatives, review_labels, edited_labels = {}, {}, {}
    rows, sensitivity = [], []
    for region in regions:
        keep = region.candidates[0]
        offset = tuple(s.start for s in region.roi)
        summaries = []
        review = region.region_id in selection.review_regions
        for candidate in region.candidates:
            identifier = candidate.hypothesis_id
            accepted = (
                selection.chosen.get(region.region_id, keep.hypothesis_id) == identifier
            )
            summary = _summary(candidate.labels, spacing)
            summaries.append(summary)
            alternatives[identifier] = (candidate.labels, offset)
            if accepted and candidate.action != "keep":
                changed = candidate.labels != keep.labels
                affected = set(np.unique(keep.labels[changed])) - {0}
                involved = changed | np.isin(keep.labels, list(affected))
                for label in set(np.unique(candidate.labels[involved])) - {0}:
                    edited_labels[int(label)] = (region.region_id, candidate.action)
            if accepted and review:
                for label in set(np.unique(selection.labels[region.roi])) - {0}:
                    review_labels.setdefault(int(label), region.region_id)
            rows.append(
                {
                    "image_id": image_id,
                    "region_id": region.region_id,
                    "hypothesis_id": identifier,
                    "parent_hypothesis_id": None
                    if candidate.action == "keep"
                    else keep.hypothesis_id,
                    "action": candidate.action,
                    "raw_score": scores[identifier],
                    "renderer_residual": residuals.get(identifier),
                    "accepted": accepted,
                    "reason": selection.decisions.get(identifier, "not_selected"),
                    "mask_reference": f"alternatives.zarr::{identifier}",
                    "candidate_count": len(region.candidates),
                    "candidate_volume_summary": summary,
                    **dict(zip((f"offset_{a}" for a in "zyx"), offset, strict=True)),
                    **dict(
                        zip(
                            (f"size_{a}" for a in "zyx"),
                            candidate.labels.shape,
                            strict=True,
                        )
                    ),
                }
            )
        sensitivity.append(_range_row(image_id, region, review, summaries, spacing))
    return rows, sensitivity, alternatives, review_labels, edited_labels


# "analytic-local" and "observation" score each edit by how much better it explains
# the image where it edits, with the analytic and the learned renderer.
LOCAL_METHODS = ("analytic-local", "observation")
LEARNED_METHODS = ("direct", "predictive", "observation")
METHODS = (
    "analytic",
    "analytic-local",
    "direct",
    "predictive",
    "observation",
    "boundary",
)


class Omnimorphic:
    """Refine a normal 3D grayscale image, optionally from supplied instance labels."""

    def __init__(
        self,
        *,
        method="analytic",
        threshold=0.01,
        ambiguity_margin=0.02,
        renderer=None,
        bundle: "LearnedBundle | None" = None,
        action_bias=None,
    ):
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        if method in LEARNED_METHODS and bundle is None:
            raise ValueError("Learned scoring requires SafeTensors weights")
        if any(not math.isfinite(v) or v < 0 for v in (threshold, ambiguity_margin)):
            raise ValueError(
                "Score margin and threshold must be finite and nonnegative"
            )
        self.action_bias = validate_action_bias(action_bias)
        self.method = method
        self.threshold = threshold
        self.ambiguity_margin = ambiguity_margin
        self.renderer = renderer or AnalyticRenderer()
        self.bundle = bundle
        self.weights_checksum = None
        self.calibration_checksum: str | None = None

    @classmethod
    def from_pretrained(cls, path, *, device="cpu", method="predictive", **options):
        """Load the inference bundle, never a training checkpoint."""
        from .learning import LearnedBundle

        root = Path(path)
        model = cls(
            method=method, bundle=LearnedBundle.load(root, device=device), **options
        )
        model.weights_checksum = _bundle_checksum(root)
        return model

    def predict(
        self,
        image,
        *,
        axes="ZYX",
        voxel_size_um=None,
        initial_labels=None,
        image_id=None,
        input_uri=None,
        baseline_identity=None,
        include_evidence=False,
    ):
        """Predict one volume and retain all local alternatives and their scores."""
        if self.method == "boundary" and voxel_size_um is None:
            raise ValueError("Boundary edits need voxel sizes in micrometers")
        start = time.perf_counter()
        original, normalized, spacing, norm = prepare_image(
            image, axes=axes, voxel_size_um=voxel_size_um
        )
        image_warnings = [
            "Observation model is approximate; scores are not probabilities."
        ]
        physical = spacing if voxel_size_um is not None else None
        if physical is None:
            message = "No voxel size supplied; segmentation and centroids use voxel coordinates."
            warnings.warn(message, stacklevel=2)
            image_warnings.append(message)
        input_checksum = array_checksum(original)
        image_id = image_id or input_checksum
        baseline = (
            watershed_labels(normalized, spacing)
            if initial_labels is None
            else prepare_labels(initial_labels, original.shape)
        )
        boundary = self.method == "boundary"
        regions = (
            generate_candidates(
                baseline,
                spacing,
                halo=BOUNDARY_HALO,
                boundary_offsets_um=BOUNDARY_OFFSETS_UM,
            )
            if boundary
            else generate_candidates(baseline, spacing)
        )
        scores, residuals, evidence = self._score(
            regions,
            normalized,
            spacing,
            include_evidence,
            unclipped=original if boundary else None,
            intensity_range=float(norm["high"] - norm["low"]) or 1.0,
        )
        selection = select_candidates(
            baseline,
            regions,
            scores,
            threshold=self.threshold,
            ambiguity_margin=self.ambiguity_margin,
            action_bias=self.action_bias,
        )
        rows, sensitivity, alternatives, review, edited = _collect(
            image_id,
            regions,
            selection,
            scores,
            residuals,
            physical,
        )
        for row in rows:
            key = row["hypothesis_id"]
            row["evidence_reference"] = (
                f"evidence.zarr::{key}" if key in evidence else None
            )
        objects = [
            {
                **row,
                "image_id": image_id,
                "review_flag": row["label_id"] in review,
                "region_id": review.get(
                    row["label_id"], edited.get(row["label_id"], (None,))[0]
                ),
            }
            for row in morphology(selection.labels, physical)
        ]
        provenance = {
            "schema_version": "0.1",
            "ome_ngff_version": "0.4",
            "run_id": uuid.uuid4().hex,
            "image_id": image_id,
            "input_uri": input_uri,
            "input_checksum": input_checksum,
            "input_checksum_kind": "omnimorphic-array-sha256",
            "model_weights_checksum": self.weights_checksum,
            "axes": axes,
            "voxel_size_um": physical,
            "centroid_units": "micrometer" if physical is not None else "voxel_index",
            "baseline": {
                "identity": baseline_identity
                or ("watershed" if initial_labels is None else "supplied"),
                "checksum": array_checksum(baseline),
                "version": _version() if initial_labels is None else None,
            },
            "package_version": _version(),
            "package_commit": os.environ.get("OMNIMORPHIC_SOURCE_REVISION"),
            "dataset_provenance": None,
            "config": {
                "method": self.method,
                "threshold": self.threshold,
                "ambiguity_margin": self.ambiguity_margin,
                "action_bias": dict(self.action_bias),
                "passes": 1,
                **(
                    {
                        "analytic_renderer": {
                            "foreground": self.renderer.foreground,
                            "background": self.renderer.background,
                            "sigma_um": self.renderer.sigma_um,
                            **(
                                {"fit_split": "train"}
                                if self.calibration_checksum
                                else {}
                            ),
                        },
                        "calibration_sha256": self.calibration_checksum,
                    }
                    if boundary
                    else {}
                ),
            },
            "seed": None,
            "normalization": norm,
            "hardware": {
                "machine": platform.machine(),
                "node": platform.node(),
                "device": str(getattr(self.bundle, "device", "cpu")),
            },
            "runtime_seconds": time.perf_counter() - start,
            "warnings": image_warnings,
            "evidence": "predicted normalized observations and observed-minus-predicted residuals; not acquisitions",
        }
        return Result(
            selection.labels,
            pa.Table.from_pylist(objects, schema=OBJECTS),
            pa.Table.from_pylist(rows, schema=HYPOTHESES),
            _lineage(baseline, selection.labels, image_id, edited),
            pa.Table.from_pylist(sensitivity, schema=SENSITIVITY),
            baseline,
            original,
            alternatives,
            evidence,
            provenance,
        )

    def _score(
        self,
        regions,
        image,
        spacing,
        include_evidence,
        *,
        unclipped=None,
        intensity_range=1.0,
    ):
        scores, residuals, evidence = {}, {}, {}
        render = (
            self.bundle.render
            if self.method in ("predictive", "observation")
            else self.renderer
        )
        for region in regions:
            observed = image[region.roi]
            keys = _titles(region.candidates)
            if self.method == "boundary":
                scores.update(
                    boundary_evidence(
                        region,
                        observed,
                        spacing,
                        self.renderer,
                        unclipped=None
                        if unclipped is None
                        else np.asarray(unclipped[region.roi], dtype=np.float32),
                        intensity_range=intensity_range,
                    )
                )
            elif self.method in LOCAL_METHODS:
                gains = local_evidence(
                    region, observed, lambda labels: render(labels, spacing)
                )
                scores.update(zip(keys, map(float, gains.values()), strict=True))
            elif self.method in ("direct", "predictive"):
                local_scores, errors = self.bundle.score(
                    self.method, region, observed, spacing
                )
                scores.update(zip(keys, map(float, local_scores), strict=True))
                if errors is not None:
                    residuals.update(
                        (key, float(val))
                        for key, val in zip(keys, errors, strict=True)
                        if val is not None
                    )
            if (
                self.method in ("analytic", "boundary")
                or self.method in LOCAL_METHODS
                or include_evidence
            ):
                for key, candidate in zip(keys, region.candidates, strict=True):
                    predicted = render(candidate.labels, spacing)
                    residual = observed - predicted
                    if self.method == "analytic":
                        residuals[key] = float(np.abs(residual).mean(dtype=np.float64))
                        scores[key] = -residuals[key]
                    elif self.method == "boundary" or self.method in LOCAL_METHODS:
                        residuals[key] = float(np.abs(residual).mean(dtype=np.float64))
                    if include_evidence:
                        evidence[key] = (
                            predicted,
                            residual,
                            tuple(s.start for s in region.roi),
                        )
        return scores, residuals, evidence
