"""Render matched slices from the learned-model export and frozen transfer test."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
import zarr
from boundary_bbbc050 import (
    CALIBRATION_SHA,
    IMAGES_SHA,
    LABELS_SHA,
    SEGMENTER_RECEIPT_SHA,
    SEGMENTER_SHA,
    SPACING,
    _check,
    _metrics,
    _tiff,
)
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries

from omnimorphic import Omnimorphic
from omnimorphic.calibrate import load_calibration, load_fitted_renderer
from omnimorphic.candidates import generate_candidates
from omnimorphic.data import prepare_image, prepare_labels
from omnimorphic.refine import refine_region, select_candidates
from omnimorphic.segmenter import instances_from_prediction
from omnimorphic.unet import load_segmenter, predict_volume


def paint(image, labels=None, color=(103, 238, 174)):
    gray = np.rint(255 * np.clip(image, 0, 1)).astype(np.uint8)
    pixels = np.repeat(gray[..., None], 3, axis=-1)
    if labels is not None:
        pixels[find_boundaries(labels, mode="inner")] = color
    return Image.fromarray(pixels)


def learned_panels(export):
    rows = pq.read_table(export / "hypotheses.parquet").to_pylist()
    decisions = [r for r in rows if r["accepted"] and r["action"] != "keep"]
    edit = sorted(decisions, key=lambda r: r["hypothesis_id"])[0]
    key, keep = edit["hypothesis_id"], edit["parent_hypothesis_id"]
    volume = zarr.open_group(export / "image.ome.zarr", mode="r")
    masks = zarr.open_group(export / "alternatives.zarr", mode="r")
    initial, proposed = np.asarray(masks[keep][:]), np.asarray(masks[key][:])
    changed = initial != proposed
    z = int(changed.sum(axis=(1, 2)).argmax())
    assert changed[z].any()
    evidence = zarr.open_group(export / "evidence.zarr", mode="r")
    before = np.asarray(evidence[keep]["predicted_observation"][z])
    after = np.asarray(evidence[key]["predicted_observation"][z])
    observed = before + np.asarray(evidence[keep]["signed_residual"][z])
    np.testing.assert_allclose(
        observed, after + np.asarray(evidence[key]["signed_residual"][z]), atol=1e-6
    )
    offset = masks[keep].attrs["offset_zyx"]
    window = tuple(slice(i, i + n) for i, n in zip(offset, changed.shape, strict=True))
    assert np.array_equal(
        volume["labels/baseline/0"][window][changed], initial[changed]
    )
    assert np.array_equal(
        volume["labels/omnimorphic/0"][window][changed], proposed[changed]
    )
    return [
        ("Observed fluorescence", paint(observed)),
        ("Observed + object to delete", paint(observed, changed[z], (255, 128, 100))),
        ("Predicted: keep object", paint(before)),
        ("Predicted: delete object", paint(after)),
    ], {"hypothesis": key, "slice_z": z, "accepted_edits": len(decisions)}


def external_panels(args):
    frozen = json.loads(args.transfer.read_text())
    row = min(
        (
            r
            for r in frozen["rows"]
            if r["methods"]["E9"]["tp"] + r["methods"]["E9"]["fp"] == 0
        ),
        key=lambda r: r["image_id"],
    )
    frame = row["image_id"]
    with ZipFile(args.images) as archive:
        image = _tiff(archive, f"Images/test/Images/{frame}.tif")
    with ZipFile(args.labels) as archive:
        reference = prepare_labels(
            _tiff(archive, f"GroundTruth/test/GroundTruth_QCANet/{frame}.tif"),
            image.shape,
        )
    _, normalized, spacing, _ = prepare_image(image, voxel_size_um=SPACING)
    model, receipt = load_segmenter(args.segmenter)
    baseline = instances_from_prediction(
        *predict_volume(model, normalized, patch=tuple(receipt["patch_zyx"])), spacing
    )
    renderer = load_fitted_renderer(json.loads(args.calibration.read_text()))
    regions = generate_candidates(baseline, spacing)
    scores = {
        k: v
        for region in regions
        for k, v in refine_region(region, normalized[region.roi], spacing, renderer)[
            0
        ].items()
    }
    analytic = select_candidates(
        baseline, regions, scores, **load_calibration(args.calibration, "E3")
    ).labels
    boundary = (
        Omnimorphic(
            method="boundary",
            renderer=renderer,
            **load_calibration(args.calibration, "E9"),
        )
        .predict(image, initial_labels=baseline, voxel_size_um=spacing)
        .labels
    )
    for method, labels in zip(
        ("E0", "E3", "E9"), (baseline, analytic, boundary), strict=True
    ):
        assert _metrics(reference, labels) == row["methods"][method], method
    z = int((reference > 0).sum(axis=(1, 2)).argmax())
    return [
        ("Manual reference", paint(normalized[z], reference[z], (112, 199, 255))),
        ("E0: starting masks", paint(normalized[z], baseline[z])),
        ("E3: analytic result", paint(normalized[z], analytic[z])),
        ("E9: empty mask", paint(normalized[z], boundary[z])),
    ], {"external_frame": frame, "external_slice_z": z}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "export",
        "transfer",
        "images",
        "labels",
        "segmenter",
        "calibration",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for path, expected in (
        (args.images, IMAGES_SHA),
        (args.labels, LABELS_SHA),
        (args.segmenter, SEGMENTER_SHA),
        (args.calibration, CALIBRATION_SHA),
        (args.segmenter.with_suffix(".json"), SEGMENTER_RECEIPT_SHA),
    ):
        _check(path, expected)
    learned, first = learned_panels(args.export)
    external, second = external_panels(args)
    figure = Image.new("RGB", (1044, 640), "#172530")
    draw = ImageDraw.Draw(figure)
    for y, title, panels in (
        (12, "Learned image predictor | same slice and brightness scale", learned),
        (328, f"Independent transfer | {second['external_frame']}", external),
    ):
        draw.text((16, y), title, fill="#f0f7ff", font_size=24)
        for index, (label, panel) in enumerate(panels):
            x = 16 + 256 * index
            draw.text((x, y + 39), label, fill="#f0f7ff", font_size=18)
            width, height = panel.size
            scale = 242 / max(width, height)
            resized = panel.resize(
                (round(width * scale), round(height * scale)), Image.Resampling.NEAREST
            )
            figure.paste(resized, (x + (242 - resized.width) // 2, y + 67))
    figure.save(args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps(first | second, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
