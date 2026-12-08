import hashlib
import json

import numpy as np
import pytest

from omnimorphic.cli import trigger
from omnimorphic.smoke import SPACING, fixture


def test_cuda_cli_refuses_unapproved_sunk_node(monkeypatch, tmp_path):
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    monkeypatch.setenv("SLURMD_NODENAME", "not-approved")
    output = tmp_path / "must-not-exist"
    with pytest.raises(SystemExit) as exc:
        trigger(["demo", "--learned", "--device", "cuda", "--output", str(output)])
    assert exc.value.code == 2
    assert not output.exists()


def test_train_evaluate_segment_cli_tiny(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from omnimorphic import Omnimorphic

    torch.set_num_threads(1)
    rows = []
    for index, split in enumerate(("train", "validation", "test")):
        image, labels, baseline = fixture(index)
        files = {}
        for field, array in (
            ("image", image),
            ("labels", labels),
            ("baseline", baseline),
        ):
            path = tmp_path / f"{split}-{field}.npy"
            np.save(path, array, allow_pickle=False)
            files[field] = path.name
        rows.append(
            {
                **files,
                "image_id": split,
                "specimen_id": split,
                "split": split,
                "voxel_size_um": SPACING,
            }
        )
    manifest = tmp_path / "splits.json"
    manifest.write_text(json.dumps({"baseline_provenance_opt_out": True, "rows": rows}))
    weights = tmp_path / "pilot.safetensors"
    trigger(
        [
            "train",
            "--manifest",
            str(manifest),
            "--width",
            "4",
            "--steps",
            "1",
            "--output",
            str(weights),
        ]
    )
    assert (tmp_path / "pilot.safetensors.training.json").is_file()
    loaded = Omnimorphic.from_pretrained(weights)
    assert loaded.weights_checksum == hashlib.sha256(weights.read_bytes()).hexdigest()
    report = tmp_path / "report.json"
    trigger(
        [
            "evaluate",
            "--manifest",
            str(manifest),
            "--weights",
            str(weights),
            "--engineering-only",
            "--output",
            str(report),
        ]
    )
    metrics = json.loads(report.read_text())
    assert set(metrics["test"]["methods"]) == {f"E{i}" for i in range(9)}
    diagnosed = tmp_path / "diagnosed.json"
    records_path = tmp_path / "records.json"
    trigger(
        [
            "evaluate",
            "--manifest",
            str(manifest),
            "--weights",
            str(weights),
            "--engineering-only",
            "--diagnostics",
            str(records_path),
            "--output",
            str(diagnosed),
        ]
    )
    assert json.loads(diagnosed.read_text()) == metrics
    records = json.loads(records_path.read_text())
    assert records and {r["split"] for r in records} == {"validation", "test"}
    assert records[0]["candidates"][0]["action"] == "keep"
    boundary = tmp_path / "boundary.json"
    boundary_records = tmp_path / "boundary-records.json"
    trigger(
        [
            "evaluate",
            "--manifest",
            str(manifest),
            "--weights",
            str(weights),
            "--engineering-only",
            "--boundary-offsets",
            "--boundary-diagnostics",
            str(boundary_records),
            "--output",
            str(boundary),
        ]
    )
    with_boundary = json.loads(boundary.read_text())
    assert "E9" in with_boundary["test"]["methods"]
    for method in (f"E{i}" for i in range(9)):
        assert (
            with_boundary["test"]["methods"][method]["images"]
            == metrics["test"]["methods"][method]["images"]
        )
    assert json.loads(boundary_records.read_text())
    replay = tmp_path / "frozen-report.json"
    trigger(
        [
            "evaluate",
            "--manifest",
            str(manifest),
            "--weights",
            str(weights),
            "--engineering-only",
            "--boundary-offsets",
            "--frozen-calibration",
            str(boundary),
            "--output",
            str(replay),
        ]
    )
    frozen_metrics = json.loads(replay.read_text())
    assert frozen_metrics["validation"] is None
    assert frozen_metrics["test"] == with_boundary["test"]
    assert frozen_metrics["settings"] == with_boundary["settings"]
    output = tmp_path / "segment"
    trigger(
        [
            "segment",
            "--image",
            str(tmp_path / "test-image.npy"),
            "--weights",
            str(weights),
            "--initial-labels",
            str(tmp_path / "test-baseline.npy"),
            "--voxel-size-um",
            *map(str, SPACING),
            "--output",
            str(output),
        ]
    )
    assert (
        json.loads((output / "run.json").read_text())["model_weights_checksum"]
        == loaded.weights_checksum
    )


def test_renderer_check_cli_reports_validation_decision_and_marks_test_exploratory(
    tmp_path,
):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    rows = []
    for index, split in enumerate(("train", "validation", "test")):
        image, labels, baseline = fixture(index)
        files = {}
        for field, array in (
            ("image", image),
            ("labels", labels),
            ("baseline", baseline),
        ):
            path = tmp_path / f"{split}-{field}.npy"
            np.save(path, array, allow_pickle=False)
            files[field] = path.name
        rows.append(
            {
                **files,
                "image_id": split,
                "specimen_id": split,
                "split": split,
                "voxel_size_um": SPACING,
            }
        )
    manifest = tmp_path / "splits.json"
    manifest.write_text(json.dumps({"baseline_provenance_opt_out": True, "rows": rows}))
    weights = tmp_path / "pilot.safetensors"
    trigger(
        [
            "train",
            "--manifest",
            str(manifest),
            "--width",
            "4",
            "--steps",
            "2",
            "--output",
            str(weights),
        ]
    )
    report = tmp_path / "renderer.json"
    trigger(
        [
            "renderer-check",
            "--manifest",
            str(manifest),
            "--weights",
            str(weights),
            "--output",
            str(report),
        ]
    )
    result = json.loads(report.read_text())
    assert result["validation"]["volumes"] == 1
    assert result["test"]["exploratory"] is True
    assert "exploratory" not in result["validation"]
    learned = result["validation"]["learned_l1"]
    analytic = result["validation"]["analytic_l1"]
    assert result["decision"]["keep_learned_renderer"] is (learned < analytic)
    assert "validation" in result["decision"]["rule"]
    with pytest.raises(SystemExit):
        trigger(
            [
                "renderer-check",
                "--manifest",
                str(manifest),
                "--weights",
                str(weights),
                "--output",
                str(report),
            ]
        )
