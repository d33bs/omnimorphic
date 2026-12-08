"""Predict segmenter baselines and build scorer-training manifests.

Stage 2 of the segmenter-baseline plan: score the analytic renderer's ranking
against a real segmenter's errors, then train the direct/predictive scorers on
the training frames' candidate pools and evaluate E0-E5 on the held-out frames.
The segmenter (job 90 weights) is used only to make baselines; the scorers
never see the evaluation frames' images or labels.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from omnimorphic.data import prepare_image, prepare_labels
from omnimorphic.segmenter import (
    DOWNSAMPLE,
    downsample_image,
    instances_from_prediction,
    upsample_labels,
)
from omnimorphic.segmenter_pilot import pilot_rows, require_segmenter_sunk_cuda

# omnimorphic.unet imports torch, so keep that import inside predict(); the
# helper subcommands run in torch-free environments.

SPACING = (2.0, 0.208, 0.208)
DEFAULT_PATCH = (24, 96, 96)
DEFAULT_SEGMENTER_NAME = "job 90 U-Net segmenter"
PROVENANCE = "BlastoSPIM 1.0 train archive; mirrored on Figshare"


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _locate(data_dirs: list[Path], name: str) -> Path:
    """Find a staged input across the given directories."""
    for base in data_dirs:
        candidate = base / name
        if candidate.exists():
            return candidate.resolve()
    raise ValueError(f"missing staged input: {name} in {[str(d) for d in data_dirs]}")


def predict(args: argparse.Namespace, rows: list[dict]) -> None:
    """Segment every staged frame and save baseline masks, ledger and manifests."""
    from omnimorphic.unet import load_segmenter, predict_volume

    args.output.mkdir(parents=True, exist_ok=False)
    device = "cuda" if args.gpu else "cpu"
    if args.gpu:
        require_segmenter_sunk_cuda()
    model, receipt = load_segmenter(args.segmenter, "cuda" if args.gpu else "cpu")
    ledger = []
    for row in rows:
        frame = row["frame"]
        raw = np.load(
            _locate(args.data, f"{frame}.image.npy"), mmap_mode="r", allow_pickle=False
        )
        prepare_labels(
            np.load(
                _locate(args.data, f"{frame}.masks.npy"),
                mmap_mode="r",
                allow_pickle=False,
            ),
            raw.shape,
        )
        image = prepare_image(
            downsample_image(raw),
            voxel_size_um=(
                SPACING[0],
                SPACING[1] * DOWNSAMPLE,
                SPACING[2] * DOWNSAMPLE,
            ),
        )[1]
        probability, distance = predict_volume(
            model,
            image,
            patch=tuple(receipt.get("patch_zyx", DEFAULT_PATCH)),
            device=device,
        )
        labels = upsample_labels(
            instances_from_prediction(probability, distance, SPACING), raw.shape
        )
        path = args.output / f"{frame}.baseline.npy"
        np.save(path, labels, allow_pickle=False)
        ledger.append(f"{_hash(path)}  {path.name}")
        print(f"{frame}: {len(np.unique(labels[labels > 0]))} objects", flush=True)
    with (args.output / "baselines.sha256").open("x") as stream:
        stream.write("\n".join(ledger) + "\n")
    name = getattr(args, "segmenter_name", None) or DEFAULT_SEGMENTER_NAME
    note = (
        f"Engineering only. The baseline comes from the {name}; "
        "groups are inferred from file metadata, not verified embryos. The "
        "evaluation frames never touched segmenter or scorer training. The "
        "benchmark roles follow run_benchmark: train rows only fit the "
        "renderer's foreground/background intensities, the validation frame "
        "only selects gate settings, and the test frames are the reported ones."
    )
    common = {"scientific": False, "baseline_provenance_opt_out": True}
    segmenter_source = f"{name} (weights {_hash(args.segmenter)})"

    def bench_row(row: dict, role: str) -> dict:
        return {
            "image_id": row["frame"],
            "specimen_id": row["group"],
            "split": role,
            "image": str(_locate(args.data, f"{row['frame']}.image.npy")),
            "labels": str(_locate(args.data, f"{row['frame']}.masks.npy")),
            "baseline": f"{row['frame']}.baseline.npy",
            "voxel_size_um": list(SPACING),
            "baseline_source": segmenter_source,
            "baseline_exposed_specimens": [],
            "source_provenance": PROVENANCE,
        }

    manifest_rows = [bench_row(row, "train") for row in rows if row["split"] == "train"]
    if not manifest_rows:
        raise ValueError("scorer training needs at least one train frame")
    with (args.output / "scorer-train.json").open("x") as stream:
        json.dump(
            {"note": note, "rows": manifest_rows, **common},
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")
    evaluation = [row for row in rows if row["split"] == "evaluation"]
    if len(evaluation) < 2:
        raise ValueError("scorer evaluation needs at least two evaluation frames")
    # The benchmark needs every role. Train rows only fit the renderer's two
    # intensity means (two frames are enough); the first evaluation frame
    # drives gate selection only; the remaining evaluation frames are the
    # reported test set. One frame per group, so no group is measured twice.
    extra = set(getattr(args, "validation", None) or [])
    names = {row["frame"] for row in evaluation[1:]}
    if extra - names:
        raise ValueError(
            f"--validation must name evaluation frames after the first: {sorted(extra - names)}"
        )
    eval_rows = [
        *[bench_row(row, "train") for row in rows if row["split"] == "train"][:2],
        bench_row(evaluation[0], "validation"),
        *[
            bench_row(row, "validation" if row["frame"] in extra else "test")
            for row in evaluation[1:]
        ],
    ]
    overlap = {row["specimen_id"] for row in eval_rows if row["split"] != "train"} & {
        row["specimen_id"] for row in manifest_rows
    }
    if overlap:
        raise ValueError(f"an evaluation frame shares a training specimen: {overlap}")
    missing = [
        row["image_id"]
        for row in eval_rows
        if not Path(row["image"]).exists() or not Path(row["labels"]).exists()
    ]
    if missing:
        raise ValueError(f"staged inputs missing for {missing}")
    with (args.output / "scorer-eval.json").open("x") as stream:
        json.dump(
            {"note": note, "rows": eval_rows, **common},
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")
    with (args.output / "prediction.json").open("x") as stream:
        json.dump(
            {
                "segmenter_sha256": _hash(args.segmenter),
                "segmenter_patch_zyx": receipt.get("patch_zyx", DEFAULT_PATCH),
                "weights_manifest_sha256": receipt.get("input_manifest_sha256", ""),
            },
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


def verify(args: argparse.Namespace) -> dict:
    """Read back the metrics with an independent load of the scorer weights."""
    from omnimorphic.learning import LearnedBundle

    evaluation = [
        row["frame"] for row in pilot_rows(args.frames) if row["split"] == "evaluation"
    ]
    frame_ids = evaluation[1:]  # the first evaluation frame only selects gates
    report = json.loads(args.metrics.read_text())
    LearnedBundle.load(args.weights, device="cpu")
    names = json.loads((Path(args.baselines) / "scorer-eval.json").read_text())
    roles = {row["image_id"]: row["split"] for row in names["rows"]}
    if roles.get(evaluation[0]) != "validation":
        raise ValueError(f"expected {evaluation[0]} as the validation frame")
    missing = [
        action
        for action in ("E0", "E1", "E2", "E3", "E4", "E5")
        if action not in report.get("test", {}).get("methods", {})
    ]
    if missing:
        raise ValueError(f"evaluation metrics lack {missing}")
    seen = [image["image_id"] for image in report["test"]["methods"]["E0"]["images"]]
    if sorted(seen) != sorted(frame_ids):
        raise ValueError(f"evaluation metrics cover {seen}, expected {frame_ids}")
    for action in ("E2", "E4"):
        method = report["test"]["methods"][action]
        if any(image["pq"] is None for image in method["images"]):
            raise ValueError(f"missing per-image PQ under {action}")
    ledger = dict(
        line.split()[::-1]
        for line in (args.baselines / "baselines.sha256").read_text().splitlines()
    )
    prediction = json.loads((args.baselines / "prediction.json").read_text())
    for frame in frame_ids:
        name = f"{frame}.baseline.npy"
        if _hash(args.baselines / name) != ledger.get(name):
            raise ValueError(f"baseline ledger mismatch: {name}")
    if _hash(args.segmenter) != prediction["segmenter_sha256"]:
        raise ValueError("scorer weights were trained against a different segmenter")
    return {
        "frames": frame_ids,
        "scorers_sha256": _hash(args.weights),
        "segmenter_sha256": prediction["segmenter_sha256"],
    }


def limit_train(args: argparse.Namespace) -> None:
    """Write a scorer-training manifest that keeps only the first ``count`` rows.

    Scorer training holds every training volume in memory at full resolution, so
    the number of training frames is bounded by the node's memory. Baseline paths
    become absolute because they were relative to the source manifest's folder.
    """
    document = json.loads(args.manifest.read_text())
    rows = document["rows"]
    if not 1 <= args.count <= len(rows):
        raise ValueError(f"--count must be between 1 and {len(rows)}")
    base = args.manifest.resolve().parent
    kept = [{**r, "baseline": str((base / r["baseline"]).resolve())} for r in rows]
    with args.output.open("x") as stream:
        json.dump(
            {**document, "rows": kept[: args.count]},
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


def smoke_eval(args: argparse.Namespace) -> None:
    """Write a small benchmark manifest from a full one, for a short timed check.

    Keeps the first two train rows (they only fit the renderer's intensity
    means), relabels one evaluation frame as validation and another as test.
    The result is for checking that new frames run and for timing; it is never
    a reported benchmark.
    """
    document = json.loads(args.eval_manifest.read_text())
    rows = document["rows"]
    if args.validation == args.test:
        raise ValueError("--validation and --test must name different frames")
    evaluation = {
        r["image_id"]: r for r in rows if r["split"] in ("validation", "test")
    }
    for name in (args.validation, args.test):
        if name not in evaluation:
            raise ValueError(f"{name} is not an evaluation frame in this manifest")
    base = args.eval_manifest.resolve().parent

    def absolute(row: dict) -> dict:
        # Relative baseline paths are relative to the source manifest's folder.
        return {**row, "baseline": str((base / row["baseline"]).resolve())}

    keep = [
        *[absolute(r) for r in rows if r["split"] == "train"][:2],
        {**absolute(evaluation[args.validation]), "split": "validation"},
        {**absolute(evaluation[args.test]), "split": "test"},
    ]
    with args.output.open("x") as stream:
        json.dump({**document, "rows": keep}, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    smoke_args = sub.add_parser(
        "smoke-eval", help="build a small benchmark manifest for a timed check"
    )
    smoke_args.add_argument("--eval-manifest", type=Path, required=True)
    smoke_args.add_argument("--validation", required=True)
    smoke_args.add_argument("--test", required=True)
    smoke_args.add_argument("--output", type=Path, required=True)
    limit_args = sub.add_parser(
        "limit-train", help="keep only the first rows of a scorer-training manifest"
    )
    limit_args.add_argument("--manifest", type=Path, required=True)
    limit_args.add_argument("--count", type=int, required=True)
    limit_args.add_argument("--output", type=Path, required=True)
    predict_args = sub.add_parser(
        "predict", help="segment staged frames; write baselines and manifests"
    )
    predict_args.add_argument("--segmenter", type=Path, required=True)
    predict_args.add_argument("--frames", type=Path, required=True)
    predict_args.add_argument("--data", action="append", type=Path, required=True)
    predict_args.add_argument("--output", type=Path, required=True)
    predict_args.add_argument("--gpu", action="store_true")
    predict_args.add_argument(
        "--validation",
        action="append",
        help="also use this evaluation frame to choose gate settings (repeatable)",
    )
    predict_args.add_argument(
        "--segmenter-name",
        default=DEFAULT_SEGMENTER_NAME,
        help="how the manifests describe the segmenter that made the baselines",
    )
    verify_args = sub.add_parser("verify", help="read back scorer metrics and ledgers")
    verify_args.add_argument("--frames", type=Path, required=True)
    verify_args.add_argument("--metrics", type=Path, required=True)
    verify_args.add_argument("--weights", type=Path, required=True)
    verify_args.add_argument("--segmenter", type=Path, required=True)
    verify_args.add_argument("--baselines", type=Path, required=True)
    verify_args.add_argument(
        "--receipt",
        type=Path,
        help="where to write the receipt (default: verified.json in --baselines)",
    )
    args = parser.parse_args()
    if args.command == "predict":
        predict(args, pilot_rows(args.frames))
    elif args.command == "smoke-eval":
        smoke_eval(args)
    elif args.command == "limit-train":
        try:
            limit_train(args)
        except ValueError as error:
            parser.error(str(error))
    else:
        result = verify(args)
        result["read_back"] = "passed"
        receipt = args.receipt or args.baselines / "verified.json"
        with receipt.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
