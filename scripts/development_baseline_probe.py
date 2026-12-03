"""Compare a fixed thresholded baseline on previously exposed development frames.

Development tuning tool: sweeps reference-guided oracle selection (E5) against
the unedited baseline (E0) under one fixed configuration. Never run it on a
held-out split; E5 uses ground truth and is a local proposal oracle only.
"""

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from omnimorphic.candidates import generate_candidates
from omnimorphic.metrics import instance_metrics
from omnimorphic.refine import select_candidates

SPACING = (2.0, 0.208, 0.208)
FRAME_IDS = ("M3_005", "H10_015", "H9_002")


def thresholded_components(
    image: np.ndarray,
    sigma_zyx: tuple[float, float, float],
    percentile: float,
    min_voxels: int,
    max_voxels: int,
) -> tuple[np.ndarray, float]:
    """Deterministic smoothed percentile-threshold instance masks."""
    smooth = ndi.gaussian_filter(image.astype(np.float32), sigma_zyx)
    threshold = float(np.percentile(smooth[::2, ::4, ::4], percentile))
    labels, _ = ndi.label(smooth > threshold)
    sizes = np.bincount(labels.ravel())
    keep = (sizes >= min_voxels) & (sizes <= max_voxels)
    keep[0] = False
    del smooth
    return (
        np.where(keep, np.cumsum(keep, dtype=np.uint32), np.uint32(0))[labels],
        threshold,
    )


def probe(
    root: Path,
    *,
    sigma_zyx: tuple[float, float, float],
    percentile: float,
    min_voxels: int,
    max_voxels: int,
) -> dict:
    details = {"E0": [], "E5": []}
    for image_id in FRAME_IDS:
        started = time.perf_counter()
        arrays = []
        for kind in ("image", "masks"):
            with gzip.GzipFile(root / f"{image_id}_{kind}_0001.npy.gz") as stream:
                arrays.append(np.load(stream, allow_pickle=False))
        image, truth = arrays
        labels, threshold = thresholded_components(
            image, sigma_zyx, percentile, min_voxels, max_voxels
        )
        regions = generate_candidates(labels, SPACING)
        scores = {
            c.hypothesis_id: float(instance_metrics(truth[r.roi], c.labels)["pq"])
            for r in regions
            for c in r.candidates
        }
        selected = select_candidates(
            labels, regions, scores, threshold=0, ambiguity_margin=0
        )
        for name, prediction in (("E0", labels), ("E5", selected.labels)):
            row = instance_metrics(truth, prediction)
            actions = sorted({c.action for r in regions for c in r.candidates})
            accepted = {
                a: sum(
                    c.action == a
                    and selected.decisions.get(c.hypothesis_id) == "accepted"
                    for r in regions
                    for c in r.candidates
                )
                if name == "E5"
                else 0
                for a in actions
            }
            details[name].append(
                {
                    "image_id": image_id,
                    "specimen_id": image_id.rsplit("_", 1)[0],
                    **row,
                    **accepted,
                    "threshold": threshold,
                    "proposal_regions": len(regions),
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
        print(
            image_id,
            details["E0"][-1]["pq"],
            details["E5"][-1]["pq"],
            flush=True,
        )
    methods = {
        name: {
            "pq": float(np.mean([r["pq"] for r in rows])),
            "specimen_pq": {r["specimen_id"]: r["pq"] for r in rows},
            "images": rows,
        }
        for name, rows in details.items()
    }
    return {
        "kind": "native_volume_baseline_probe",
        "engineering_only": True,
        "test": {
            "methods": methods,
            "paired": {
                "E5_minus_E0": {"mean": methods["E5"]["pq"] - methods["E0"]["pq"]}
            },
        },
        "provenance": {
            "scope": "Previously exposed development series only; same parameters for all; not held-out.",
            "baseline": (
                f"Gaussian {sigma_zyx} voxels; volume percentile {percentile} threshold "
                f"(sampled every 2x4x4); 6-connected; {min_voxels} to {max_voxels} voxels"
            ),
            "configuration_selection": "Single fixed configuration chosen from a small sweep on these same volumes; per-volume tuning was not applied.",
            "voxel_size_um_zyx": SPACING,
            "frames": FRAME_IDS,
            "confidence_interval": "Not reported for an exploratory, three-series comparison.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sigma", nargs=3, type=float, default=(0.55, 3.0, 3.0))
    parser.add_argument("--percentile", type=float, default=99.5)
    parser.add_argument("--min-voxels", type=int, default=500)
    parser.add_argument("--max-voxels", type=int, default=200_000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    data = probe(
        args.pairs,
        sigma_zyx=tuple(args.sigma),
        percentile=args.percentile,
        min_voxels=args.min_voxels,
        max_voxels=args.max_voxels,
    )
    with args.output.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
