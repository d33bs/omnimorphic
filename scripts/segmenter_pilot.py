"""Train, score and verify the provisional-group U-Net baseline pilot."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from omnimorphic.data import prepare_image, prepare_labels
from omnimorphic.segmenter import (
    DOWNSAMPLE,
    downsample_image,
    downsample_labels,
    instances_from_prediction,
    upsample_labels,
)
from omnimorphic.segmenter_pilot import (
    evaluate,
    measures,
    pilot_rows,
    require_segmenter_sunk_cuda,
    summarize_groups,
)
from omnimorphic.unet import (
    MULTIPLE,
    Volume,
    load_segmenter,
    predict_volume,
    save_segmenter,
    train_segmenter,
)

SPACING = (2.0, 0.208, 0.208)
NETWORK_SPACING = (SPACING[0], SPACING[1] * DOWNSAMPLE, SPACING[2] * DOWNSAMPLE)


def write_json(path: Path, data: dict) -> None:
    with path.open("x") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def arrays(data: Path, frame: str) -> tuple[np.ndarray, np.ndarray]:
    raw = np.load(data / f"{frame}.image.npy", mmap_mode="r", allow_pickle=False)
    truth = np.load(data / f"{frame}.masks.npy", mmap_mode="r", allow_pickle=False)
    return raw, prepare_labels(truth, raw.shape)


def network_image(raw: np.ndarray) -> np.ndarray:
    return prepare_image(downsample_image(raw), voxel_size_um=NETWORK_SPACING)[1]


def training_volumes(data: Path, rows: list[dict]) -> list[Volume]:
    volumes = []
    for row in rows:
        raw, truth = arrays(data, row["frame"])
        image = network_image(raw)
        labels = downsample_labels(truth)
        if not labels.any():
            raise ValueError(f"training frame {row['frame']} has no downsampled labels")
        volumes.append(Volume.from_arrays(image, labels, NETWORK_SPACING))
    return volumes


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_device(device: str) -> dict:
    if device != "cuda":
        return {"device": device, "torch": str(torch.__version__)}
    require_segmenter_sunk_cuda()
    if torch.cuda.device_count() != 1 or "B300" not in torch.cuda.get_device_name(0):
        raise RuntimeError("expected exactly one B300 in the allocation")
    sample = torch.arange(4, device=device).float()
    if torch.dot(sample, sample).item() != 14.0:
        raise RuntimeError("CUDA arithmetic probe failed")
    return {
        "device": device,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }


def evaluation_rows(rows: list[dict], only: list[str] | None) -> list[dict]:
    """The evaluation rows to score, optionally limited to the named frames."""
    evaluation = [row for row in rows if row["split"] == "evaluation"]
    if not only:
        return evaluation
    names = {row["frame"] for row in evaluation}
    missing = [frame for frame in only if frame not in names]
    if missing:
        raise ValueError(f"{missing} is not an evaluation frame in this manifest")
    return [row for row in evaluation if row["frame"] in only]


def run(args: argparse.Namespace, rows: list[dict]) -> None:
    started = time.perf_counter()
    runtime = verify_device(args.device)
    train = [row for row in rows if row["split"] == "train"]
    if args.train_limit:
        train = train[: args.train_limit]
    evaluation = evaluation_rows(rows, args.only)
    args.output.mkdir(parents=True, exist_ok=False)
    patch = tuple(args.patch)
    print(f"Train: {len(train)} volumes, {args.steps} steps", flush=True)
    volumes = training_volumes(args.data, train)
    model, losses = train_segmenter(
        volumes,
        steps=args.steps,
        patch=patch,
        width=args.width,
        seed=args.seed,
        batch_size=args.batch_size,
        device=args.device,
        amp=args.device == "cuda",
    )
    if not np.isfinite(losses).all():
        raise ValueError("training produced nonfinite loss")
    weights = args.output / "segmenter.safetensors"
    save_segmenter(
        model,
        weights,
        {
            "steps": args.steps,
            "seed": args.seed,
            "patch_zyx": patch,
            "batch_size": args.batch_size,
            "xy_factor": DOWNSAMPLE,
            "native_spacing_zyx_um": SPACING,
            "runtime": runtime,
            "normalization": "Mean XY blocks then 1st/99th percentile per volume",
            "train_frames": [row["frame"] for row in train],
            "input_manifest_sha256": digest(args.manifest),
            "loss": losses,
        },
    )
    del model, volumes
    model, _ = load_segmenter(weights, args.device)
    frames = []
    for row in evaluation:
        frame = row["frame"]
        print(f"Evaluate: {frame}", flush=True)
        raw, truth = arrays(args.data, frame)
        probability, distance = predict_volume(
            model,
            network_image(raw),
            patch=patch,
            device=args.device,
            batch_size=args.batch_size,
            amp=args.device == "cuda",
        )
        if not np.isfinite(probability).all() or not np.isfinite(distance).all():
            raise ValueError(f"nonfinite prediction: {frame}")
        low = instances_from_prediction(probability, distance, NETWORK_SPACING)
        baseline = upsample_labels(low, raw.shape)
        image = prepare_image(raw, voxel_size_um=SPACING)[1]
        metrics, oracle = evaluate(frame, baseline, truth, image, SPACING)
        frames.append(
            {"frame": frame, "group": row["group"], "shape_zyx": raw.shape, **metrics}
        )
        for kind, labels in (("baseline", baseline), ("oracle", oracle)):
            np.save(args.output / f"{frame}.{kind}.npy", labels, allow_pickle=False)
        print(
            f"{frame}: PQ {metrics['baseline']['pq']:.3f}, oracle {metrics['oracle']['pq']:.3f}",
            flush=True,
        )
    write_json(
        args.output / "metrics.json",
        {
            "engineering_only": True,
            "group_basis": "Inferred groups; embryo identities unverified",
            "runtime": runtime,
            "elapsed_seconds": time.perf_counter() - started,
            "weights_sha256": digest(weights),
            "frames": frames,
            **summarize_groups(frames),
        },
    )


def verify(args: argparse.Namespace, rows: list[dict]) -> None:
    weights = args.output / "segmenter.safetensors"
    model, receipt = load_segmenter(weights)
    report = json.loads((args.output / "metrics.json").read_text())
    expected = evaluation_rows(rows, args.only)
    if not all(
        torch.isfinite(value).all().item() for value in model.state_dict().values()
    ):
        raise ValueError("saved weights are nonfinite")
    if report["weights_sha256"] != digest(weights) or receipt[
        "input_manifest_sha256"
    ] != digest(args.manifest):
        raise ValueError("saved weights or input manifest checksum mismatch")
    if (
        len(receipt["loss"]) != receipt["steps"]
        or not np.isfinite(receipt["loss"]).all()
    ):
        raise ValueError("saved loss history is incomplete or nonfinite")
    verified = []
    for row, saved in zip(expected, report["frames"], strict=True):
        frame = row["frame"]
        raw, truth = arrays(args.data, frame)
        if (frame, row["group"], list(raw.shape)) != (
            saved["frame"],
            saved["group"],
            saved["shape_zyx"],
        ):
            raise ValueError(f"saved evaluation coverage mismatch: {frame}")
        for kind in ("baseline", "oracle"):
            labels = np.load(
                args.output / f"{frame}.{kind}.npy", mmap_mode="r", allow_pickle=False
            )
            if (
                labels.dtype != np.uint32
                or labels.shape != raw.shape
                or measures(truth, labels) != saved[kind]
            ):
                raise ValueError(
                    f"saved {kind} labels do not match reported metrics: {frame}"
                )
        if saved["oracle_gain"] != saved["oracle"]["pq"] - saved["baseline"]["pq"]:
            raise ValueError(f"saved oracle gain mismatch: {frame}")
        verified.append(frame)
    if any(
        report[key] != value
        for key, value in summarize_groups(report["frames"]).items()
    ):
        raise ValueError("saved group summary mismatch")
    write_json(
        args.output / "verified.json",
        {"frames": verified, "weights_sha256": digest(weights)},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--patch", type=int, nargs=3, default=(24, 96, 96))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--train-limit",
        type=int,
        help="train on only the first N training rows of the manifest",
    )
    parser.add_argument(
        "--only",
        action="append",
        help="score only this evaluation frame (repeatable); the rest are skipped",
    )
    args = parser.parse_args()
    if args.train_limit is not None and args.train_limit < 1:
        parser.error("--train-limit must be at least 1")
    if min(args.steps, args.batch_size, args.width) < 1 or any(
        size < divisor or size % divisor
        for size, divisor in zip(args.patch, MULTIPLE, strict=True)
    ):
        parser.error(f"positive sizes required; patch must be a multiple of {MULTIPLE}")
    torch.set_num_threads(1)
    rows = pilot_rows(args.manifest)
    try:
        evaluation_rows(rows, args.only)
    except ValueError as error:
        parser.error(str(error))
    if args.verify:
        verify(args, rows)
    else:
        run(args, rows)


if __name__ == "__main__":
    main()
