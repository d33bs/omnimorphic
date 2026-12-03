"""Local, ground-truth-supervised full-volume oracle pilot."""

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .baseline import watershed_labels
from .candidates import generate_candidates
from .data import prepare_image, prepare_labels
from .metrics import instance_metrics
from .refine import select_candidates


def _load(path: Path) -> np.ndarray:
    if path.name.endswith(".npy.gz"):
        with gzip.open(path, "rb") as stream:
            array = np.load(stream, allow_pickle=False)
    elif path.suffix == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        raise ValueError("input must be .npy or .npy.gz")
    if array.ndim != 3 or array.dtype.kind not in "biuf":
        raise ValueError("input must be a numeric 3D ZYX array; pickle is disabled")
    return array


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_pilot(
    image: str | Path,
    truth: str | Path,
    valid: str | Path | None,
    spacing: tuple[float, float, float],
    image_id: str,
    specimen_id: str,
    output: str | Path,
    *,
    full_annotation: bool = False,
    source_receipt: str | Path | None = None,
    max_roi_voxels: int = 8_000_000,
) -> dict:
    """Run an explicit local oracle evaluation and write compact artifacts."""
    if valid is None and not full_annotation:
        raise ValueError("--valid is required unless --full-annotation is explicit")
    if len(spacing) != 3 or any(not np.isfinite(v) or v <= 0 for v in spacing):
        raise ValueError("voxel size must contain three positive finite numbers")
    paths = {"image": Path(image), "truth": Path(truth)}
    if valid is not None:
        paths["valid"] = Path(valid)
    if source_receipt is not None:
        paths["source_receipt"] = Path(source_receipt)
    started = time.perf_counter()
    raw_image = _load(paths["image"])
    gt = prepare_labels(_load(paths["truth"]), raw_image.shape)
    _, normalized, spacing, normalization = prepare_image(
        raw_image, voxel_size_um=spacing
    )
    mask = (
        np.ones(raw_image.shape, dtype=bool) if valid is None else _load(paths["valid"])
    )
    if mask.dtype.kind != "b" or mask.shape != raw_image.shape or not np.any(mask):
        raise ValueError(
            "valid mask must be boolean, match shape, and contain valid voxels"
        )
    loaded = time.perf_counter()
    baseline = watershed_labels(normalized, spacing)
    del normalized
    segmented = time.perf_counter()
    regions = generate_candidates(baseline, spacing, max_roi_voxels=max_roi_voxels)
    proposed = time.perf_counter()
    scores = {}
    diagnostics = []
    for region in regions:
        local_truth, local_valid = gt[region.roi], mask[region.roi]
        baseline_score = None
        for candidate in region.candidates:
            metrics = instance_metrics(local_truth, candidate.labels, local_valid)
            score = float(metrics["pq"])
            scores[candidate.hypothesis_id] = score
            if candidate.action == "keep":
                baseline_score = score
            else:
                diagnostics.append(
                    {
                        "region_id": region.region_id,
                        "candidate_id": candidate.hypothesis_id,
                        "action": candidate.action,
                        "local_pq": score,
                        "local_detection_precision_50": metrics[
                            "detection_precision_50"
                        ],
                        "local_pq_gain": score - baseline_score,
                    }
                )
    selection = select_candidates(
        baseline, regions, scores, threshold=0, ambiguity_margin=0
    )
    oracle = selection.labels
    reconciled = time.perf_counter()

    def method(array: np.ndarray) -> dict:
        metrics = instance_metrics(gt, array, mask)
        pq = float(metrics["pq"])
        return {
            **metrics,
            "specimen_pq": {specimen_id: pq},
            "images": [{"image_id": image_id, "specimen_id": specimen_id, **metrics}],
        }

    e0, e5 = method(baseline), method(oracle)
    counts = {
        "proposed": {
            action: sum(c.action == action for r in regions for c in r.candidates)
            for action in ("split", "merge")
        },
        "accepted": {
            action: sum(
                c.action == action
                and selection.decisions.get(c.hypothesis_id) == "accepted"
                for r in regions
                for c in r.candidates
            )
            for action in ("split", "merge")
        },
    }
    report = {
        "kind": "native_volume_oracle_pilot",
        "engineering_only": True,
        "test": {
            "methods": {"E0": e0, "E5": e5},
            "paired": {"E5_minus_E0": {"mean": e5["pq"] - e0["pq"]}},
        },
        "shape_zyx": list(raw_image.shape),
        "axis_order": "ZYX",
        "voxel_size_um_zyx": list(spacing),
        "image_id": image_id,
        "specimen_id": specimen_id,
        "supervision": {
            "kind": "full_annotation" if valid is None else "valid_mask",
            "valid_voxels": int(mask.sum()),
            "total_voxels": int(mask.size),
            "oracle_uses_local_ground_truth": True,
            "proposals_use_e0_labels_only": True,
        },
        "counts": {
            "baseline_instances": int(np.unique(baseline[baseline > 0]).size),
            "oracle_instances": int(np.unique(oracle[oracle > 0]).size),
            "truth_instances_in_valid": int(np.unique(gt[mask & (gt > 0)]).size),
            **counts,
        },
        "candidate_regions": [
            {
                "region_id": r.region_id,
                "roi_zyx": [[s.start, s.stop] for s in r.roi],
                "roi_voxels": int(np.prod([s.stop - s.start for s in r.roi])),
                "candidates": [c.hypothesis_id for c in r.candidates],
                "chosen": selection.chosen[r.region_id],
            }
            for r in regions
        ],
        "candidate_diagnostics": diagnostics,
        "roi_policy": {
            "requested_max_roi_voxels": max_roi_voxels,
            "oversize_regions_omitted": "not counted; generator skips ROIs above cap",
        },
        "input_sha256": {key: _hash(path) for key, path in paths.items()},
        "source_receipt": str(paths["source_receipt"])
        if source_receipt is not None
        else None,
        "normalization": {
            **normalization,
            "percentiles": list(normalization["percentiles"]),
        },
        "timing_seconds": {
            "load": loaded - started,
            "watershed": segmented - loaded,
            "proposal": proposed - segmented,
            "oracle_scoring_reconciliation": reconciled - proposed,
            "total": reconciled - started,
        },
    }
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    np.save(destination / "baseline.npy", baseline)
    np.save(destination / "oracle.npy", oracle)
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "truth", "image-id", "specimen-id", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--valid")
    parser.add_argument("--full-annotation", action="store_true")
    parser.add_argument(
        "--voxel-size-um", type=float, nargs=3, required=True, metavar=("Z", "Y", "X")
    )
    parser.add_argument("--source-receipt")
    parser.add_argument("--max-roi-voxels", type=int, default=8_000_000)
    args = parser.parse_args()
    run_pilot(
        args.image,
        args.truth,
        args.valid,
        tuple(args.voxel_size_um),
        args.image_id,
        args.specimen_id,
        args.output,
        full_annotation=args.full_annotation,
        source_receipt=args.source_receipt,
        max_roi_voxels=args.max_roi_voxels,
    )


if __name__ == "__main__":
    main()
