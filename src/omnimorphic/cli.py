"""Command-line entry points for prediction and controlled experiments."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from . import Omnimorphic
from .baseline import watershed_labels
from .data import load_manifest, prepare_image, read_volume
from .model import METHODS


def _segment(args):
    options = {}
    boundary = args.method == "boundary"
    if boundary and (args.weights or args.device != "cpu"):
        raise ValueError("Boundary scoring runs on CPU without learned weights")
    if boundary and args.calibration is None:
        raise ValueError(
            "Boundary scoring needs an E9 benchmark report via --calibration"
        )
    for name in ("threshold", "ambiguity_margin"):
        if getattr(args, name) is not None:
            options[name] = getattr(args, name)
    if args.calibration is not None:
        from .calibrate import load_calibration, load_fitted_renderer

        if options:
            raise ValueError("--calibration already sets the threshold and margin")
        method = args.calibration_method
        if boundary and method not in (None, "E9"):
            raise ValueError("Boundary scoring requires E9 calibration")
        options = load_calibration(args.calibration, "E9" if boundary else method)
        if boundary:
            document = json.loads(args.calibration.read_text())
            if not isinstance(document, dict) or "settings" not in document:
                raise ValueError("Boundary scoring needs an E9 benchmark report")
            options["renderer"] = load_fitted_renderer(document)
    elif args.calibration_method is not None:
        raise ValueError("--calibration-method needs --calibration")
    if args.weights:
        model = Omnimorphic.from_pretrained(
            args.weights,
            method=args.method or "predictive",
            device=args.device,
            **options,
        )
    else:
        model = Omnimorphic(method=args.method or "analytic", **options)
    if boundary and args.calibration is not None:
        with args.calibration.open("rb") as stream:
            model.calibration_checksum = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    if args.device != "cpu" and model.method in ("analytic", "analytic-local"):
        raise ValueError(
            "Analytic segmentation runs on CPU; use learned weights for CUDA"
        )
    image = read_volume(args.image, array_path=args.image_array)
    baseline = (
        read_volume(args.initial_labels, array_path=args.labels_array)
        if args.initial_labels
        else None
    )
    result = model.predict(
        image,
        axes=args.axes,
        voxel_size_um=args.voxel_size_um,
        initial_labels=baseline,
        image_id=args.image_id,
        input_uri=str(args.image),
        baseline_identity=args.baseline_identity,
        include_evidence=args.evidence,
    )
    return result.save(args.output)


def _training_volumes(rows, splits: tuple[str, ...]) -> dict:
    """Load reference-labelled volumes for the named splits."""
    from .learning import TrainingVolume

    volumes = {split: [] for split in splits}
    for row in rows:
        if row.split not in volumes:
            continue
        image, reference, baseline, valid = row.load()
        if reference is None:
            raise ValueError(f"Reference labels required for {row.image_id}")
        _, normalized, spacing, _ = prepare_image(
            image, voxel_size_um=row.voxel_size_um
        )
        if baseline is None:
            baseline = watershed_labels(normalized, spacing)
        volumes[row.split].append(
            TrainingVolume(normalized, reference, baseline, spacing, valid)
        )
    return volumes


def _train(args):
    from .learning import train_bundle

    receipt = args.output.with_name(args.output.name + ".training.json")
    if args.output.exists() or receipt.exists():
        raise FileExistsError(args.output)
    volumes = _training_volumes(load_manifest(args.manifest), ("train", "validation"))
    bundle = train_bundle(
        volumes["train"],
        validation=volumes["validation"],
        device=args.device,
        steps=args.steps,
        width=args.width,
        seed=args.seed,
        checkpoint=args.checkpoint,
        checkpoint_interval=args.checkpoint_interval,
        resume=args.resume,
        delete_weight=args.delete_weight,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bundle.save(args.output)
    with args.manifest.open("rb") as stream:
        manifest_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    with receipt.open("x") as stream:
        json.dump(
            {
                "manifest_sha256": manifest_sha,
                "seed": args.seed,
                "steps": args.steps,
                "width": args.width,
                "device": args.device,
                "delete_weight": args.delete_weight,
                "train_volumes": len(volumes["train"]),
                "validation_volumes": len(volumes["validation"]),
            },
            stream,
            indent=2,
        )
        stream.write("\n")
    return args.output


def _evaluate(args):
    from .benchmark import run_benchmark
    from .learning import LearnedBundle

    if args.output.exists():
        raise FileExistsError(args.output)
    if args.diagnostics is not None and args.diagnostics.exists():
        raise FileExistsError(args.diagnostics)
    bundle = LearnedBundle.load(args.weights, device=args.device)
    started = time.perf_counter()
    records = [] if args.diagnostics is not None else None
    if args.boundary_diagnostics is not None and not args.boundary_offsets:
        raise ValueError("--boundary-diagnostics needs --boundary-offsets")
    if args.boundary_diagnostics is not None and args.boundary_diagnostics.exists():
        raise FileExistsError(args.boundary_diagnostics)
    boundary_records = [] if args.boundary_diagnostics is not None else None

    def progress(message: str) -> None:
        elapsed = time.perf_counter() - started
        print(f"[{elapsed:8.1f} s] {message}", file=sys.stderr, flush=True)

    report = run_benchmark(
        args.manifest,
        bundle,
        seed=args.seed,
        engineering_only=args.engineering_only,
        progress=progress,
        diagnostics=records,
        calibrate_actions=args.calibrate_actions,
        boundary_offsets=args.boundary_offsets,
        boundary_diagnostics=boundary_records,
        frozen_calibration=args.frozen_calibration,
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if records is not None:
        with args.diagnostics.open("x") as stream:
            json.dump(records, stream, allow_nan=False)
            stream.write("\n")
    if boundary_records is not None:
        with args.boundary_diagnostics.open("x") as stream:
            json.dump(boundary_records, stream, allow_nan=False)
            stream.write("\n")
    return args.output


def _renderer_check(args):
    from .learning import LearnedBundle

    if args.output.exists():
        raise FileExistsError(args.output)
    volumes = _training_volumes(load_manifest(args.manifest), ("validation", "test"))
    bundle = LearnedBundle.load(args.weights, device=args.device)
    validation = bundle.reconstruction(volumes["validation"], args.seed)
    test = bundle.reconstruction(volumes["test"], args.seed)
    keep = validation["learned_l1"] < validation["analytic_l1"]
    report = {
        "seed": args.seed,
        "validation": validation,
        "test": {**test, "exploratory": True},
        "decision": {
            "rule": (
                "keep the learned renderer only if its masked L1 is below the "
                "analytic renderer's on the validation frames; test frames are "
                "reported but never used to decide"
            ),
            "keep_learned_renderer": keep,
        },
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return args.output


def _demo(args):
    from .smoke import run_smoke

    return run_smoke(args.output, device=args.device, learned=args.learned)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    segment = commands.add_parser(
        "segment", help="Refine a complete 3D fluorescence volume"
    )
    segment.add_argument("--image", required=True, type=Path)
    segment.add_argument("--image-array", help="Explicit Zarr array path")
    segment.add_argument("--initial-labels", type=Path)
    segment.add_argument("--labels-array", help="Explicit Zarr labels array path")
    segment.add_argument("--baseline-identity")
    segment.add_argument("--image-id")
    segment.add_argument("--axes", default="ZYX", choices=("ZYX",))
    segment.add_argument(
        "--voxel-size-um", nargs=3, type=float, metavar=("Z", "Y", "X")
    )
    segment.add_argument("--weights", type=Path)
    segment.add_argument(
        "--method",
        choices=METHODS,
    )
    segment.add_argument(
        "--calibration",
        type=Path,
        help="gate settings and per-action offsets fitted on validation frames "
        "(a settings JSON, or a benchmark report with --calibration-method)",
    )
    segment.add_argument(
        "--calibration-method",
        help="which method's settings to read from a benchmark report, e.g. E8",
    )
    segment.add_argument("--threshold", type=float)
    segment.add_argument("--ambiguity-margin", type=float)
    segment.add_argument("--evidence", action="store_true")
    segment.set_defaults(run=_segment)
    train = commands.add_parser(
        "train", help="Train the renderer and two matched rankers"
    )
    train.add_argument("--manifest", required=True, type=Path)
    train.add_argument(
        "--steps", type=int, required=True, help="Maximum steps per training stage"
    )
    train.add_argument("--width", type=int, default=96)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--checkpoint", type=Path)
    train.add_argument(
        "--checkpoint-interval",
        type=int,
        default=1,
        help="Checkpoint every N optimizer steps",
    )
    train.add_argument(
        "--resume", action="store_true", help="Resume a trusted local checkpoint"
    )
    train.add_argument(
        "--delete-weight",
        type=float,
        default=1.0,
        help="Ranking-loss weight for candidate pairs that involve a delete",
    )
    train.set_defaults(run=_train)
    evaluate = commands.add_parser(
        "evaluate", help="Run the controlled E0-E5 comparison"
    )
    evaluate.add_argument("--manifest", required=True, type=Path)
    evaluate.add_argument("--weights", required=True, type=Path)
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--engineering-only", action="store_true")
    evaluate.add_argument(
        "--diagnostics",
        type=Path,
        help="also write one record per region: candidates, truth, scores, decisions",
    )
    calibration = evaluate.add_mutually_exclusive_group()
    calibration.add_argument(
        "--calibrate-actions",
        action="store_true",
        help="fit one score offset per action type on validation frames only",
    )
    calibration.add_argument(
        "--frozen-calibration",
        type=Path,
        help="reuse renderer and settings from a benchmark report; score test only",
    )
    evaluate.add_argument(
        "--boundary-offsets",
        action="store_true",
        help="also score E9: edits plus trim and extend moves of the boundary",
    )
    evaluate.add_argument(
        "--boundary-diagnostics",
        type=Path,
        help="write E9's per-candidate records (needs --boundary-offsets)",
    )
    evaluate.set_defaults(run=_evaluate)
    check = commands.add_parser(
        "renderer-check",
        help="Compare the learned and analytic renderers on held-out frames",
    )
    check.add_argument("--manifest", required=True, type=Path)
    check.add_argument("--weights", required=True, type=Path)
    check.add_argument("--seed", type=int, default=0)
    check.set_defaults(run=_renderer_check)
    demo = commands.add_parser("demo", help="Run a tiny synthetic end-to-end example")
    demo.add_argument(
        "--learned",
        action="store_true",
        help="Also train and reload smoke-only weights",
    )
    demo.set_defaults(run=_demo)
    for command in (segment, train, evaluate, check, demo):
        command.add_argument(
            "--output", required=True, type=Path, help="A new output path"
        )
        command.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    return parser


def trigger(argv=None):
    """Run the Omnimorphic CLI."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.device == "cuda":
            from .segmenter_pilot import require_segmenter_sunk_cuda

            require_segmenter_sunk_cuda()
        print(args.run(args))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"omnimorphic: {exc}\n")


if __name__ == "__main__":
    trigger()
