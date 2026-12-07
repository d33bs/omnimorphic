"""Rebuild the model's label outputs on one test frame, for the 3D diff figure.

Replays the benchmark's edit selection from the candidate scores it recorded
(`evaluate --diagnostics`), with the settings it fitted on validation frames.
Each variant must reproduce the per-frame PQ that the benchmark saved for it, or
the script stops. No GPU and no model weights are needed. The raw image, masks
and baseline are cropped to a box that holds every edit, and the crop is saved
next to the full-frame PQ and voxel counts.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from omnimorphic.candidates import generate_candidates
from omnimorphic.diffview import classify_label_diff
from omnimorphic.metrics import instance_metrics
from omnimorphic.refine import select_candidates

SPACING = (2.0, 0.208, 0.208)
MAX_CROP_VOXELS = 40_000_000
METHOD_NAMES = {
    "E3": "Analytic renderer evidence (E3)",
    "E6": "Learned renderer residual (E6)",
    "E7": "Analytic change-local evidence (E7)",
    "E8": "Learned change-local evidence (E8)",
}
TOLERANCE = 1e-9
LEARNED = ("E4", "E6", "E8")


def _recorded_scores(records: list[dict], frame: str, method: str) -> dict[str, float]:
    return {
        c["id"]: float(c["scores"][method])
        for r in records
        if r["split"] == "test" and r["image_id"] == frame
        for c in r["candidates"]
    }


def _recorded_pq(report: dict, key: str, frame: str) -> float:
    (image,) = [
        i for i in report["test"]["methods"][key]["images"] if i["image_id"] == frame
    ]
    return float(image["pq"])


def replay(
    initial: np.ndarray,
    reference: np.ndarray,
    spacing: tuple[float, float, float],
    frame: str,
    records: list[dict],
    calibrated: dict,
    uncalibrated: dict,
    method: str,
    also: str | None = None,
    weights_label: str = "",
) -> dict:
    """Return each variant's labels, PQ and voxel counts, all from the full frame."""
    regions = generate_candidates(initial, spacing)
    wanted = {c.hypothesis_id for r in regions for c in r.candidates}
    initial_pq = float(instance_metrics(reference, initial)["pq"])
    for report in (calibrated, uncalibrated):
        if abs(_recorded_pq(report, "E0", frame) - initial_pq) > TOLERANCE:
            raise ValueError("the baseline PQ does not match the saved benchmark")

    def named(scorer: str) -> str:
        base = METHOD_NAMES.get(scorer, scorer)
        if scorer in LEARNED and weights_label:
            return f"{base}, {weights_label}"
        return base

    name = named(method)
    plan = {
        "calibrated": (
            f"{name}, calibrated gates and offsets",
            method,
            calibrated,
        ),
        "uncalibrated": (
            f"{name}, one shared gate (before calibration)",
            method,
            uncalibrated,
        ),
        "learned_scorer": (
            (
                f"Learned predictive scorer (E4, {weights_label}), as benchmarked"
                if weights_label
                else "Learned predictive scorer (E4), as benchmarked"
            ),
            "E4",
            calibrated,
        ),
        "oracle": (
            "Reference oracle (uses the answer; upper bound, not a method)",
            "E5",
            calibrated,
        ),
    }
    if also is not None:
        plan["also_calibrated"] = (
            f"{named(also)}, calibrated gates and offsets",
            also,
            calibrated,
        )
    variants, labels = {}, {}
    for key, (label, scorer, report) in plan.items():
        scores = _recorded_scores(records, frame, scorer)
        if set(scores) != wanted:
            raise ValueError(
                "recorded candidates do not match the baseline's candidates "
                f"for {frame}: {len(scores)} recorded, {len(wanted)} generated"
            )
        settings = report["settings"][scorer]
        chosen = select_candidates(initial, regions, scores, **settings).labels
        pq = float(instance_metrics(reference, chosen)["pq"])
        recorded = _recorded_pq(report, scorer, frame)
        if abs(pq - recorded) > TOLERANCE:
            raise ValueError(
                f"{key}: replayed PQ {pq} does not match the recorded {recorded}"
            )
        labels[key] = chosen
        variants[key] = {
            "label": label,
            "method": scorer,
            "settings": settings,
            "pq": pq,
            "recorded_pq": recorded,
            "diff_full_frame": classify_label_diff(initial, chosen).counts(),
        }
    return {"initial_pq": initial_pq, "variants": variants, "labels": labels}


def crop_box(masks: list[np.ndarray], margin: int) -> tuple[slice, slice, slice]:
    """The smallest box holding every True voxel, padded and kept inside the volume."""
    union = np.zeros(masks[0].shape, bool)
    for mask in masks:
        union |= mask
    if not union.any():
        raise ValueError("no edits to crop around")
    box = []
    for axis, size in enumerate(union.shape):
        other = tuple(a for a in range(3) if a != axis)
        present = np.flatnonzero(union.any(axis=other))
        box.append(
            slice(
                max(0, int(present[0]) - margin),
                min(size, int(present[-1]) + 1 + margin),
            )
        )
    return tuple(box)


def main(args: argparse.Namespace) -> None:
    image = np.load(args.image, mmap_mode="r", allow_pickle=False)
    reference = np.load(args.reference, allow_pickle=False)
    initial = np.load(args.baseline, allow_pickle=False)
    if not (image.shape == reference.shape == initial.shape):
        raise ValueError("image, reference and baseline must have the same shape")
    spacing = tuple(args.voxel_size_um)
    records = json.loads(args.records.read_text())
    result = replay(
        initial,
        reference,
        spacing,
        args.frame,
        records,
        json.loads(args.calibrated.read_text()),
        json.loads(args.uncalibrated.read_text()),
        args.method,
        args.also,
        args.weights_label,
    )
    drawn = [key for key in result["labels"] if key != "oracle"]
    around = args.crop_around or drawn
    box = crop_box([result["labels"][k] != initial for k in around], args.margin)
    size = int(np.prod([s.stop - s.start for s in box]))
    if size > args.max_crop_voxels:
        raise ValueError(
            f"crop of {size:,} voxels exceeds {args.max_crop_voxels:,}; "
            "use --crop-around to focus on fewer variants"
        )
    arrays = {
        "image": np.ascontiguousarray(image[box]),
        "initial": initial[box],
        **{key: result["labels"][key][box] for key in drawn},
    }
    shown = {key: result["variants"][key] for key in drawn}
    for key, info in shown.items():
        info["diff"] = classify_label_diff(initial[box], arrays[key]).counts()
    meta = {
        "frame": args.frame,
        "role": "test",
        **({"note": args.note} if args.note else {}),
        "spacing_zyx_um": list(spacing),
        "shape_zyx": list(arrays["initial"].shape),
        "full_shape_zyx": list(initial.shape),
        "crop_zyx": [[s.start, s.stop] for s in box],
        "crop_around": around,
        "initial_pq": result["initial_pq"],
        "oracle_pq": result["variants"]["oracle"]["pq"],
        "variants": shown,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / f"{args.frame}-variants.npz", allow_pickle=False, **arrays
    )
    with (args.output / f"{args.frame}-variants.json").open("w") as stream:
        json.dump(meta, stream, indent=2, allow_nan=False)
    print(json.dumps(meta["variants"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--calibrated", type=Path, required=True)
    parser.add_argument("--uncalibrated", type=Path, required=True)
    parser.add_argument("--method", required=True, choices=sorted(METHOD_NAMES))
    parser.add_argument(
        "--voxel-size-um",
        nargs=3,
        type=float,
        default=list(SPACING),
        metavar=("Z", "Y", "X"),
    )
    parser.add_argument(
        "--also",
        choices=sorted(METHOD_NAMES),
        help="a second method to show next to --method, with its calibrated settings",
    )
    parser.add_argument(
        "--weights-label",
        default="",
        help="which learned weights the E4/E6/E8 variants use, shown in their labels",
    )
    parser.add_argument("--note", default="", help="a sentence for the figure caption")
    parser.add_argument("--margin", type=int, default=6)
    parser.add_argument("--max-crop-voxels", type=int, default=MAX_CROP_VOXELS)
    parser.add_argument(
        "--crop-around",
        action="append",
        help="variant to keep inside the crop (repeatable; default all)",
    )
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
