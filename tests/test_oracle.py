"""Synthetic full-volume oracle pilot checks."""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from omnimorphic.oracle import run_pilot


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    shape = (7, 9, 15)
    image = np.zeros(shape, dtype=np.uint8)
    labels = np.zeros(shape, dtype=np.uint32)
    truth = np.zeros(shape, dtype=np.uint32)
    image[1:6, 1:8, 1:6] = 1
    image[1:6, 1:8, 9:14] = 1
    image[3, 4, 6:9] = 1
    labels[image > 0] = 1
    truth[1:6, 1:8, 1:6] = 1
    truth[1:6, 1:8, 9:14] = 2
    truth[3, 4, 6:8] = 1
    truth[3, 4, 8] = 2
    paths = tuple(tmp_path / f"{name}.npy" for name in ("image", "labels", "truth"))
    for path, array in zip(paths, (image, labels, truth), strict=True):
        np.save(path, array)
    return paths


def test_full_annotation_split_headroom_and_report(tmp_path: Path) -> None:
    image, _labels, truth = _inputs(tmp_path)
    output = tmp_path / "result"
    report = run_pilot(
        image, truth, None, (1, 1, 1), "im", "sp", output, full_annotation=True
    )
    assert report["kind"] == "native_volume_oracle_pilot"
    assert report["engineering_only"] is True
    assert report["test"]["paired"]["E5_minus_E0"]["mean"] > 0
    assert report["counts"]["proposed"]["split"] >= 1
    assert report["counts"]["accepted"]["split"] >= 1
    assert report["candidate_regions"]
    assert (output / "baseline.npy").exists()
    assert (output / "oracle.npy").exists()
    assert json.loads((output / "report.json").read_text()) == report
    assert (
        report["test"]["methods"]["E5"]["specimen_pq"]["sp"]
        > report["test"]["methods"]["E0"]["pq"]
    )


def test_valid_mask_limits_scoring_and_requires_explicit_full_annotation(
    tmp_path: Path,
) -> None:
    image, _labels, truth = _inputs(tmp_path)
    valid = np.zeros((7, 9, 15), dtype=bool)
    valid[:, :, 1:7] = True
    valid_path = tmp_path / "valid.npy.gz"
    with gzip.open(valid_path, "wb") as stream:
        np.save(stream, valid)
    with pytest.raises(ValueError, match="valid"):
        run_pilot(image, truth, None, (1, 1, 1), "im", "sp", tmp_path / "missing")
    report = run_pilot(
        image, truth, valid_path, (1, 1, 1), "im", "sp", tmp_path / "masked"
    )
    assert report["supervision"]["valid_voxels"] == int(valid.sum())
    assert report["test"]["paired"]["E5_minus_E0"]["mean"] == 0
    np.testing.assert_array_equal(
        np.load(tmp_path / "masked" / "oracle.npy"),
        np.load(tmp_path / "masked" / "baseline.npy"),
    )


def test_cli_and_pickle_rejection(tmp_path: Path) -> None:
    image, _labels, truth = _inputs(tmp_path)
    command = [
        sys.executable,
        "-m",
        "omnimorphic.oracle",
        "--image",
        str(image),
        "--truth",
        str(truth),
        "--full-annotation",
        "--voxel-size-um",
        "1",
        "1",
        "1",
        "--image-id",
        "im",
        "--specimen-id",
        "sp",
        "--output",
        str(tmp_path / "cli"),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    assert (tmp_path / "cli" / "report.json").exists()
    with pytest.raises(ValueError, match=r"pickle|numeric"):
        bad = tmp_path / "bad.npy"
        np.save(bad, np.array([object()], dtype=object))
        run_pilot(
            bad,
            truth,
            None,
            (1, 1, 1),
            "im",
            "sp",
            tmp_path / "bad-output",
            full_annotation=True,
        )
