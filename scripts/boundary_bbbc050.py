"""Run the frozen, four-embryo BBBC050 v2 boundary transfer comparison."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile

from omnimorphic import Omnimorphic
from omnimorphic.calibrate import load_calibration, load_fitted_renderer
from omnimorphic.candidates import generate_candidates
from omnimorphic.compare import paired
from omnimorphic.data import prepare_image, prepare_labels
from omnimorphic.metrics import instance_metrics
from omnimorphic.refine import refine_region, select_candidates
from omnimorphic.segmenter import instances_from_prediction
from omnimorphic.unet import load_segmenter, predict_volume

SPACING = (2.0, 0.8, 0.8)
FRAMES = tuple(f"Emb{i}_t251" for i in range(1, 5))
IMAGES_SHA = "29f100abbfebfb1986b8e87eac091e86d8ec27cd8194f9a1c02c805e76b6dcd8"
LABELS_SHA = "1f19b308730dccf217c4d4dcf5745ad0fcde4eeb9f9c9306b2c8abd1fe73e5d1"
SEGMENTER_SHA = "dda4bee72553fd4d51bb84b3fbb474a56256a081b9e848ab9399d91d041a2501"
SEGMENTER_RECEIPT_SHA = (
    "1f9c90cfa393eed2620fd89af75f190acfd580eef5d12966fd2222c6e41e9093"
)
CALIBRATION_SHA = "93f24559dcbb50059015fc291e065fd7c2abba9b5f2bd4a0cbc38a7a07103745"


def _check(path: Path, expected: str) -> str:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"unexpected SHA-256 for {path.name}")
    return digest


def _tiff(archive: ZipFile, member: str) -> np.ndarray:
    return tifffile.imread(io.BytesIO(archive.read(member)))


def _metrics(reference: np.ndarray, labels: np.ndarray) -> dict:
    return dict(
        instance_metrics(reference, labels, valid=np.ones(reference.shape, bool))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("images", "labels", "segmenter", "calibration", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    hashes = {
        "images": _check(args.images, IMAGES_SHA),
        "labels": _check(args.labels, LABELS_SHA),
        "segmenter": _check(args.segmenter, SEGMENTER_SHA),
        "segmenter_receipt": _check(
            args.segmenter.with_suffix(".json"), SEGMENTER_RECEIPT_SHA
        ),
        "calibration": _check(args.calibration, CALIBRATION_SHA),
    }
    model, receipt = load_segmenter(args.segmenter)
    renderer = load_fitted_renderer(json.loads(args.calibration.read_text()))
    e3_settings = load_calibration(args.calibration, "E3")
    e9 = Omnimorphic(
        method="boundary", renderer=renderer, **load_calibration(args.calibration, "E9")
    )
    rows = []
    with ZipFile(args.images) as images, ZipFile(args.labels) as masks:
        for frame in FRAMES:
            print(f"Scoring {frame}", flush=True)
            image = _tiff(images, f"Images/test/Images/{frame}.tif")
            reference = prepare_labels(
                _tiff(masks, f"GroundTruth/test/GroundTruth_QCANet/{frame}.tif"),
                image.shape,
            )
            _, normalized, spacing, _ = prepare_image(image, voxel_size_um=SPACING)
            probability, distance = predict_volume(
                model, normalized, patch=tuple(receipt["patch_zyx"])
            )
            baseline = instances_from_prediction(probability, distance, spacing)
            regions = generate_candidates(baseline, spacing)
            legacy_scores = {
                key: score
                for region in regions
                for key, score in refine_region(
                    region, normalized[region.roi], spacing, renderer
                )[0].items()
            }
            legacy = select_candidates(baseline, regions, legacy_scores, **e3_settings)
            boundary = e9.predict(image, initial_labels=baseline, voxel_size_um=spacing)
            actions = Counter(
                r["action"]
                for r in boundary.hypotheses.to_pylist()
                if r["accepted"] and r["action"] != "keep"
            )
            scores = {
                "E0": _metrics(reference, baseline),
                "E3": _metrics(reference, legacy.labels),
                "E9": _metrics(reference, boundary.labels),
            }
            rows.append(
                {
                    "image_id": frame,
                    "specimen_id": frame.split("_")[0],
                    "shape_zyx": list(image.shape),
                    "methods": scores,
                    "E9_accepted_actions": dict(actions),
                }
            )
            print({key: (v["pq"], v["tp"]) for key, v in scores.items()}, flush=True)
    specimen = {
        m: {r["specimen_id"]: r["methods"][m]["pq"] for r in rows}
        for m in ("E0", "E3", "E9")
    }
    if any(len(v) != len(FRAMES) for v in specimen.values()):
        raise ValueError("expected one result per independent test embryo")
    result = {
        "dataset": "BBBC050 v2, publisher test embryos",
        "input_sha256": hashes,
        "voxel_size_um_zyx": SPACING,
        "baseline_input": "native grid with 1st/99th percentile normalization; no extra XY downsampling",
        "rows": rows,
        "mean_pq": {m: float(np.mean(list(v.values()))) for m, v in specimen.items()},
        "paired_E9_minus_E3": paired(specimen["E9"], specimen["E3"], seed=0),
        "paired_E9_minus_E0": paired(specimen["E9"], specimen["E0"], seed=0),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k.startswith(("mean", "paired"))},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
