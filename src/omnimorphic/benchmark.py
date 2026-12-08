"""Controlled, specimen-paired evaluation of local segmentation proposals."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from .calibrate import (
    ACTIONS,
    fit_action_biases,
    load_fitted_renderer,
    validate_action_bias,
)
from .candidates import generate_candidates
from .data import load_manifest, prepare_image

if TYPE_CHECKING:
    from .learning import LearnedBundle
from .metrics import instance_metrics, morphology
from .refine import (
    BOUNDARY_HALO,
    BOUNDARY_OFFSETS_UM,
    boundary_evidence,
    local_evidence,
    refine_region,
    select_candidates,
)
from .render import AnalyticRenderer

METHODS = ("E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8")
# E5 scores are the reference itself, so the oracle is never calibrated.
ORACLE = "E5"
# E9 only exists when boundary offsets are asked for; it has its own candidates.
BOUNDARY = "E9"
BOUNDARY_ACTIONS = (*ACTIONS, "trim", "extend")
GRID = (0.0, 0.01, 0.05, 0.1)


def _pairs(reference, prediction, valid):
    """One-to-one matches at IoU > 0.5, from a sparse contingency table.

    Only label pairs that actually overlap are counted, so the cost grows with
    the number of overlapping voxels rather than with labels x voxels. The IoU
    values and the assignment step are identical to an all-pairs count.
    """
    ref = reference[valid]
    pred = prediction[valid]
    a, ref_counts = np.unique(ref[ref > 0], return_counts=True)
    b, pred_counts = np.unique(pred[pred > 0], return_counts=True)
    if not a.size or not b.size:
        return [], len(a), len(b)
    both = (ref > 0) & (pred > 0)
    ref_index = np.searchsorted(a, ref[both])
    pred_index = np.searchsorted(b, pred[both])
    keys, overlap = np.unique(
        ref_index.astype(np.int64) * len(b) + pred_index, return_counts=True
    )
    rows, columns = np.divmod(keys, len(b))
    matrix = np.zeros((len(a), len(b)))
    matrix[rows, columns] = overlap / (
        ref_counts[rows] + pred_counts[columns] - overlap
    )
    ri, pi = linear_sum_assignment(np.where(matrix > 0.5, -matrix, 1.0))
    return (
        [
            (int(a[i]), int(b[j]))
            for i, j in zip(ri, pi, strict=True)
            if matrix[i, j] > 0.5
        ],
        len(a),
        len(b),
    )


def _measure(reference, prediction, valid, spacing):
    result: dict[str, float | int | None] = dict(
        instance_metrics(reference, prediction, valid=valid)
    )
    pairs, nr, npred = _pairs(reference, prediction, valid)
    ref_m = {
        x["label_id"]: x for x in morphology(np.where(valid, reference, 0), spacing)
    }
    pred_m = {
        x["label_id"]: x for x in morphology(np.where(valid, prediction, 0), spacing)
    }
    for field, key in (
        ("volume_error_um3", "volume_um3"),
        ("diameter_error_um", "max_diameter_um"),
    ):
        result[field] = (
            float(
                np.mean(
                    [
                        abs(float(ref_m[a][key] or 0.0) - float(pred_m[b][key] or 0.0))
                        for a, b in pairs
                    ]
                )
            )
            if pairs
            else None
        )
    result.update(
        count_error=abs(npred - nr),
        unmatched_reference=nr - len(pairs),
        unmatched_prediction=npred - len(pairs),
    )
    return result


def _heuristic(region, image, spacing):
    scores = []
    for candidate in region.candidates:
        labels = candidate.labels
        foreground = labels > 0
        contrast = (
            float(image[foreground].mean() - image[~foreground].mean())
            if foreground.any() and (~foreground).any()
            else 0.0
        )
        sizes = [np.count_nonzero(labels == x) for x in np.unique(labels) if x]
        balance = int(min(sizes)) / int(max(sizes)) if len(sizes) > 1 else 0.0
        scores.append(contrast + 0.05 * balance - 0.01 * len(sizes))
    return scores


def _auc(y, score):
    positive = sum(y)
    negative = len(y) - positive
    if not positive or not negative:
        return None
    ranks = rankdata(score)
    return float(
        (
            sum(r for r, label in zip(ranks, y, strict=True) if label)
            - positive * (positive + 1) / 2
        )
        / (positive * negative)
    )


def _view(method, regions, scores, extra):
    """The regions and scores a method works on; E9 has its own candidate set."""
    if method == BOUNDARY:
        boundary_regions, boundary_scores, _ = extra
        return boundary_regions, boundary_scores[BOUNDARY]
    return regions, scores.get(method)


def _boundary_set(
    baseline,
    image,
    reference,
    valid,
    spacing,
    renderer,
    *,
    with_truth,
    unclipped=None,
    intensity_range=1.0,
):
    """Candidates with boundary moves, E9's scores and, when asked, their truth PQ."""
    regions = generate_candidates(
        baseline,
        spacing,
        halo=BOUNDARY_HALO,
        boundary_offsets_um=BOUNDARY_OFFSETS_UM,
    )
    scores, truth = {}, {}
    for region in regions:
        values = boundary_evidence(
            region,
            image[region.roi],
            spacing,
            renderer,
            unclipped=None if unclipped is None else unclipped[region.roi],
            intensity_range=intensity_range,
        )
        if not np.all(np.isfinite(list(values.values()))):
            raise ValueError("candidate scores must be finite and aligned")
        scores.update({k: float(v) for k, v in values.items()})
        if with_truth:
            for candidate in region.candidates:
                truth[candidate.hypothesis_id] = float(
                    instance_metrics(
                        reference[region.roi],
                        candidate.labels,
                        valid=valid[region.roi],
                    )["pq"]
                )
    return regions, {BOUNDARY: scores}, truth


def _read_frozen_calibration(
    path: Path, methods: tuple[str, ...]
) -> tuple[AnalyticRenderer, dict]:
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict) or not isinstance(doc.get("settings"), dict):
        raise ValueError("frozen calibration needs benchmark settings")
    settings = doc["settings"]
    if set(settings) != set(methods[1:]):
        raise ValueError("frozen calibration does not match the requested methods")
    for method, gates in settings.items():
        if not isinstance(gates, dict) or set(gates) - {
            "threshold",
            "ambiguity_margin",
            "action_bias",
        }:
            raise ValueError(f"invalid frozen settings for {method}")
        for name in ("threshold", "ambiguity_margin"):
            value = gates.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"invalid frozen {name} for {method}")
        bias = validate_action_bias(gates.get("action_bias"))
        actions = BOUNDARY_ACTIONS if method == BOUNDARY else ACTIONS
        if set(bias) - set(actions) or (method == ORACLE and bias):
            raise ValueError(f"invalid frozen action offsets for {method}")
    return load_fitted_renderer(doc), settings


def run_benchmark(
    manifest: Path,
    bundle: LearnedBundle,
    *,
    seed: int = 0,
    engineering_only: bool = False,
    progress: Callable[[str], None] | None = None,
    diagnostics: list | None = None,
    calibrate_actions: bool = False,
    boundary_offsets: bool = False,
    boundary_diagnostics: list | None = None,
    frozen_calibration: Path | None = None,
) -> dict:
    """Evaluate six methods on locked splits. E5 uses local truth only offline.

    ``progress`` receives one short line per stage with its wall time. It only
    reports; it never changes what is computed. ``diagnostics``, when a list is
    given, receives one record per region with every candidate's action, its
    local truth PQ, each method's score and each method's selection decision.
    It only records; the result is the same with or without it.
    ``calibrate_actions`` also fits one score offset per action type for E1 to
    E4 on the validation frames only (see ``calibrate``); the test frames never
    influence it.

    ``boundary_offsets`` adds one more method, E9, with its own candidate set:
    the usual edits plus ``trim`` and ``extend`` moves of the whole boundary by
    fixed distances in micrometers (see ``refine.boundary_evidence``). It leaves
    E1 to E8 exactly as they are. ``boundary_diagnostics`` receives E9's
    per-candidate records, in the same shape as ``diagnostics``.
    ``frozen_calibration`` loads renderer and gate settings from a previous
    report and evaluates only test rows. The manifest still records all splits.
    """
    report = progress or (lambda _message: None)
    methods_run = (*METHODS, BOUNDARY) if boundary_offsets else METHODS
    if frozen_calibration is not None and calibrate_actions:
        raise ValueError("cannot refit action offsets with frozen calibration")
    frozen = (
        _read_frozen_calibration(frozen_calibration, methods_run)
        if frozen_calibration is not None
        else None
    )
    manifest = Path(manifest)
    document = (
        json.loads(manifest.read_text()) if manifest.suffix.lower() != ".csv" else None
    )
    if not engineering_only and (
        not isinstance(document, dict) or document.get("scientific") is not True
    ):
        raise ValueError(
            "scientific: true manifest required unless engineering_only=True"
        )
    rows = load_manifest(manifest)
    splits = {
        name: [row for row in rows if row.split == name]
        for name in ("train", "validation", "test")
    }
    if not all(splits.values()):
        raise ValueError("benchmark requires train, validation, and test rows")
    if any(row.labels is None or row.baseline is None for row in rows):
        raise ValueError(
            "benchmark requires reference labels and baseline in every row"
        )
    if not engineering_only and any(row.valid is None for row in rows):
        raise ValueError(
            "scientific benchmark requires explicit valid masks in every row"
        )
    settings: dict = {}
    if frozen is not None:
        renderer, settings = frozen
    else:
        renderer = AnalyticRenderer()
        train_images, train_masks = [], []
        for row in splits["train"]:
            image, labels, _, valid = row.load()
            _, image, _, _ = prepare_image(image, voxel_size_um=row.voxel_size_um)
            assert labels is not None
            mask = np.ones(image.shape, bool) if valid is None else valid
            train_images.append(image[mask])
            train_masks.append((labels[mask] > 0))
        observed = np.concatenate(train_images)
        occupied = np.concatenate(train_masks)
        if occupied.any():
            renderer.foreground = float(observed[occupied].mean())
        if (~occupied).any():
            renderer.background = float(observed[~occupied].mean())

    def prepare(split):
        volumes = []
        for row in splits[split]:
            started = time.perf_counter()
            raw, reference, baseline, valid = row.load()
            unclipped, image, spacing, info = prepare_image(
                raw, voxel_size_um=row.voxel_size_um
            )
            assert reference is not None and baseline is not None
            valid = np.ones(image.shape, bool) if valid is None else valid
            if not valid.any():
                raise ValueError("valid mask must contain at least one voxel")
            regions = generate_candidates(baseline, spacing)
            scores = {method: {} for method in METHODS[1:]}
            for region in regions:
                patch = image[region.roi]
                candidates = region.candidates
                predictive, residuals = bundle.score(
                    "predictive", region, patch, spacing
                )
                values = {
                    "E1": _heuristic(region, patch, spacing),
                    "E2": bundle.score("direct", region, patch, spacing)[0],
                    "E3": list(
                        refine_region(region, patch, spacing, renderer)[0].values()
                    ),
                    "E4": predictive,
                    "E5": [
                        instance_metrics(
                            reference[region.roi], c.labels, valid=valid[region.roi]
                        )["pq"]
                        for c in candidates
                    ],
                    # The learned renderer's own fit to the image, with no ranker.
                    "E6": [-float(r) for r in residuals],
                    # Change-local evidence: how much better each edit explains the
                    # image where it edits, under the analytic and learned renderers.
                    "E7": list(
                        local_evidence(
                            region, patch, lambda x: renderer(x, spacing)
                        ).values()
                    ),
                    "E8": list(
                        local_evidence(
                            region, patch, lambda x: bundle.render(x, spacing)
                        ).values()
                    ),
                }
                for method, nums in values.items():
                    if len(nums) != len(candidates) or not np.all(np.isfinite(nums)):
                        raise ValueError("candidate scores must be finite and aligned")
                    scores[method].update(
                        zip(
                            (c.hypothesis_id for c in candidates),
                            map(float, nums),
                            strict=True,
                        )
                    )
            extra = None
            if boundary_offsets:
                extra = _boundary_set(
                    baseline,
                    image,
                    reference,
                    valid,
                    spacing,
                    renderer,
                    unclipped=np.asarray(unclipped, dtype=np.float32),
                    intensity_range=float(info["high"] - info["low"]) or 1.0,
                    with_truth=boundary_diagnostics is not None,
                )
            volumes.append(
                (
                    row,
                    image,
                    reference,
                    baseline,
                    valid,
                    spacing,
                    regions,
                    scores,
                    extra,
                )
            )
            report(
                f"scored {split} {row.image_id}: {len(regions)} regions in "
                f"{time.perf_counter() - started:.1f} s"
            )
        return volumes

    def fit_settings():
        validation = prepare("validation")
        gates_started = time.perf_counter()

        def validation_pq(method, threshold, margin, bias=None):
            per_specimen = defaultdict(list)
            for row, _, ref, base, valid, spacing, regions, scores, extra in validation:
                use_regions, use_scores = _view(method, regions, scores, extra)
                selected = select_candidates(
                    base,
                    use_regions,
                    use_scores,
                    threshold=threshold,
                    ambiguity_margin=margin,
                    action_bias=bias,
                )
                per_specimen[row.specimen_id].append(
                    _measure(ref, selected.labels, valid, spacing)["pq"]
                )
            return float(np.mean([np.mean(v) for v in per_specimen.values()]))

        fitted = {}
        for method in methods_run[1:]:
            choices = [
                (validation_pq(method, threshold, margin), threshold, margin)
                for threshold in GRID
                for margin in GRID
            ]
            _, threshold, margin = max(choices, key=lambda x: (x[0], -x[1], -x[2]))
            fitted[method] = {"threshold": threshold, "ambiguity_margin": margin}
        report(
            f"chose gates on validation in {time.perf_counter() - gates_started:.1f} s"
        )
        if calibrate_actions:
            calibration_started = time.perf_counter()

            def fit(method):
                gate = fitted[method]
                return fit_action_biases(
                    lambda bias: validation_pq(
                        method, gate["threshold"], gate["ambiguity_margin"], bias
                    ),
                    actions=BOUNDARY_ACTIONS if method == BOUNDARY else ACTIONS,
                )

            for method in methods_run[1:]:
                if method != ORACLE:
                    fitted[method]["action_bias"] = fit(method)
            report(
                "fitted action offsets on validation in "
                f"{time.perf_counter() - calibration_started:.1f} s"
            )
        return validation, fitted

    def evaluate(volumes, role):
        per_method = {m: defaultdict(list) for m in methods_run}
        details = {m: [] for m in methods_run}
        errors, uncertainties = [], []
        for row, _, ref, base, valid, spacing, regions, scores, extra in volumes:
            chosen_by_method = {}
            for method in methods_run:
                method_regions, method_scores = _view(method, regions, scores, extra)
                selected = (
                    None
                    if method == "E0"
                    else select_candidates(
                        base, method_regions, method_scores, **settings[method]
                    )
                )
                output = base if selected is None else selected.labels
                if selected is not None:
                    chosen_by_method[method] = selected
                metrics = _measure(ref, output, valid, spacing)
                per_method[method][row.specimen_id].append(metrics)
                actions = {"split": 0, "merge": 0}
                if selected is not None:
                    for region in method_regions:
                        chosen = selected.chosen[region.region_id]
                        for candidate in region.candidates:
                            if (
                                candidate.hypothesis_id == chosen
                                and selected.decisions.get(chosen) == "accepted"
                                and candidate.action in actions
                            ):
                                actions[candidate.action] += 1
                    if method == "E4":
                        for region in regions:
                            keep = region.candidates[0]
                            alternatives = list(region.candidates[1:])
                            if not alternatives:
                                continue
                            local_valid = valid[region.roi]
                            truth = ref[region.roi]
                            baseline_quality = instance_metrics(
                                truth, keep.labels, valid=local_valid
                            )["pq"]
                            actual_error = int(baseline_quality < 1)
                            gap = max(
                                scores[method][c.hypothesis_id]
                                - scores[method][keep.hypothesis_id]
                                for c in alternatives
                            )
                            errors.append(actual_error)
                            uncertainties.append(float(abs(gap)))
                details[method].append(
                    {
                        "image_id": row.image_id,
                        "specimen_id": row.specimen_id,
                        **metrics,
                        **actions,
                    }
                )
            if boundary_diagnostics is not None and extra is not None:
                boundary_regions, boundary_scores, truth = extra
                for region in boundary_regions:
                    boundary_diagnostics.append(
                        {
                            "split": role,
                            "image_id": row.image_id,
                            "region_id": region.region_id,
                            "candidates": [
                                {
                                    "id": c.hypothesis_id,
                                    "action": c.action,
                                    "truth_pq": truth[c.hypothesis_id],
                                    "scores": {
                                        BOUNDARY: boundary_scores[BOUNDARY][
                                            c.hypothesis_id
                                        ]
                                    },
                                    "decisions": {
                                        BOUNDARY: chosen_by_method[
                                            BOUNDARY
                                        ].decisions.get(c.hypothesis_id)
                                    },
                                }
                                for c in region.candidates
                            ],
                        }
                    )
            if diagnostics is not None:
                for region in regions:
                    diagnostics.append(
                        {
                            "split": role,
                            "image_id": row.image_id,
                            "region_id": region.region_id,
                            "candidates": [
                                {
                                    "id": c.hypothesis_id,
                                    "action": c.action,
                                    "truth_pq": scores["E5"][c.hypothesis_id],
                                    "scores": {
                                        m: scores[m][c.hypothesis_id]
                                        for m in METHODS[1:]
                                    },
                                    "decisions": {
                                        m: chosen_by_method[m].decisions.get(
                                            c.hypothesis_id
                                        )
                                        for m in METHODS[1:]
                                    },
                                }
                                for c in region.candidates
                            ],
                        }
                    )
        summary = {}
        specimen_pq = {}
        for method in methods_run:
            specimen_pq[method] = {
                sid: float(np.mean([x["pq"] for x in values]))
                for sid, values in per_method[method].items()
            }
            summary[method] = {
                "pq": float(np.mean(list(specimen_pq[method].values()))),
                "specimen_pq": specimen_pq[method],
                "images": details[method],
            }
        ids = sorted(specimen_pq["E4"])
        paired = {}
        for other in ("E2", "E0"):
            differences = np.array(
                [specimen_pq["E4"][sid] - specimen_pq[other][sid] for sid in ids]
            )
            result = {"mean": float(differences.mean()), "bootstrap_95_ci": None}
            if len(ids) >= 3:
                rng = np.random.default_rng(seed)
                draws = rng.choice(
                    differences, size=(1000, len(ids)), replace=True
                ).mean(axis=1)
                result["bootstrap_95_ci"] = [
                    float(x) for x in np.quantile(draws, [0.025, 0.975])
                ]
            paired[f"E4_minus_{other}"] = result
        risk = None
        if errors:
            order = np.argsort(uncertainties)[::-1]
            risk = [
                {
                    "coverage": float(n / len(errors)),
                    "error_rate": float(np.mean(np.asarray(errors)[order[:n]])),
                }
                for n in range(1, len(errors) + 1)
            ]
        return {
            "methods": summary,
            "paired": paired,
            "error_enrichment_auroc": _auc(errors, [-x for x in uncertainties])
            if errors
            else None,
            "risk_coverage": risk,
        }

    validation_report = None
    if frozen is None:
        validation, settings = fit_settings()
        started = time.perf_counter()
        validation_report = evaluate(validation, "validation")
        report(f"evaluated validation in {time.perf_counter() - started:.1f} s")
    else:
        report("using frozen renderer and decision settings; scoring test only")
    test_volumes = prepare("test")
    started = time.perf_counter()
    test_report = evaluate(test_volumes, "test")
    report(f"evaluated test in {time.perf_counter() - started:.1f} s")
    return {
        "seed": seed,
        "engineering_only": engineering_only,
        "settings": settings,
        "analytic_renderer": {
            "foreground": renderer.foreground,
            "background": renderer.background,
            "sigma_um": renderer.sigma_um,
            "fit_split": "train",
        },
        "method_notes": {
            "E5": "Offline local proposal oracle, not a global theoretical bound.",
            **(
                {
                    BOUNDARY: "Analytic whole-patch evidence with trim and extend "
                    "moves of the boundary, judged on a per-object brightness scale."
                }
                if boundary_offsets
                else {}
            ),
            "precision": "detection_precision_50/75 are fixed-set IoU Jaccard precision, not ranked AP.",
        },
        "validation": validation_report,
        "test": test_report,
    }
