import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from omnimorphic.segmenter_pilot import evaluate, pilot_rows, summarize_groups

SPACING = (2.0, 0.208, 0.208)
ROOT = Path(__file__).parents[1]


def test_evaluate_counts_a_known_missed_nucleus_and_replays_labels():
    truth = np.zeros((8, 24, 24), np.uint32)
    truth[2:5, 4:9, 4:9] = 1
    truth[2:5, 15:20, 15:20] = 2
    baseline = truth.copy()
    baseline[baseline == 2] = 0
    result, edited = evaluate(
        "frame", baseline, truth, (truth > 0).astype(np.float32), SPACING
    )
    assert result["baseline"]["missed_entirely"] == 1
    assert result["baseline"]["pq"] == pytest.approx(2 / 3)
    assert result["oracle_gain"] == 0.0
    np.testing.assert_array_equal(edited, baseline)


def test_group_summary_does_not_overweight_a_series_with_more_frames():
    rows = [
        {"group": "a", "oracle_gain": 0.0},
        {"group": "a", "oracle_gain": 0.02},
        {"group": "b", "oracle_gain": 0.07},
    ]
    result = summarize_groups(rows)
    assert result["mean_oracle_gain"] == pytest.approx(0.04)
    assert result["groups"]["a"] == {"frames": 2, "mean_oracle_gain": 0.01}
    assert result["headroom"] == "marginal"


def test_manifest_rejects_a_group_on_both_sides(tmp_path):
    manifest = tmp_path / "inputs.json"
    manifest.write_text(
        json.dumps(
            {
                "rows": [
                    {"frame": "A_001", "group": "same", "split": "train"},
                    {"frame": "B_001", "group": "same", "split": "evaluation"},
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="share a group"):
        pilot_rows(manifest)


def test_cpu_cli_saves_reloadable_weights_metrics_and_masks(tmp_path):
    pytest.importorskip("torch")
    data = tmp_path / "data"
    data.mkdir()
    rows = []
    grid = np.indices((8, 40, 40))
    raw = (sum((grid[i] - v) ** 2 for i, v in enumerate((4, 20, 20))) < 100).astype(
        np.uint16
    )
    for name, split in (("A_001", "train"), ("B_001", "evaluation")):
        rows.append({"frame": name, "group": name[0], "split": split})
        for kind, array in (("image", raw * 200), ("masks", raw)):
            np.save(data / f"{name}.{kind}.npy", array, allow_pickle=False)
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({"rows": rows}))
    out = tmp_path / "out"
    cmd = [
        sys.executable,
        str(ROOT / "scripts/segmenter_pilot.py"),
        "--manifest",
        str(manifest),
        "--data",
        str(data),
        "--output",
        str(out),
    ]
    subprocess.run(
        [*cmd, "--steps", "2", "--width", "4", "--patch", "8", "16", "16"],
        check=True,
        timeout=45,
    )
    subprocess.run([*cmd, "--verify"], check=True, timeout=45)
    payload = json.loads((out / "metrics.json").read_text())
    assert payload["engineering_only"] is True
    assert [row["frame"] for row in payload["frames"]] == ["B_001"]
    assert (out / "segmenter.safetensors").stat().st_size > 0
    assert np.load(out / "B_001.baseline.npy").shape == raw.shape
    assert np.load(out / "B_001.oracle.npy").shape == raw.shape
    assert json.loads((out / "verified.json").read_text())["frames"] == ["B_001"]


def _two_evaluation_frames(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    grid = np.indices((8, 40, 40))
    raw = (sum((grid[i] - v) ** 2 for i, v in enumerate((4, 20, 20))) < 100).astype(
        np.uint16
    )
    rows = []
    for name, split in (
        ("A_001", "train"),
        ("B_001", "evaluation"),
        ("C_001", "evaluation"),
    ):
        rows.append({"frame": name, "group": name[0], "split": split})
        for kind, array in (("image", raw * 200), ("masks", raw)):
            np.save(data / f"{name}.{kind}.npy", array, allow_pickle=False)
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({"rows": rows}))
    return [
        sys.executable,
        str(ROOT / "scripts/segmenter_pilot.py"),
        "--manifest",
        str(manifest),
        "--data",
        str(data),
        "--output",
        str(tmp_path / "out"),
    ]


def test_only_scores_the_named_evaluation_frames_and_verify_honors_it(tmp_path):
    pytest.importorskip("torch")
    cmd = _two_evaluation_frames(tmp_path)
    train = ["--steps", "2", "--width", "4", "--patch", "8", "16", "16"]
    subprocess.run([*cmd, *train, "--only", "C_001"], check=True, timeout=45)
    subprocess.run([*cmd, "--verify", "--only", "C_001"], check=True, timeout=45)
    out = tmp_path / "out"
    report = json.loads((out / "metrics.json").read_text())
    assert [row["frame"] for row in report["frames"]] == ["C_001"]
    assert not (out / "B_001.baseline.npy").exists()
    assert json.loads((out / "verified.json").read_text())["frames"] == ["C_001"]


def test_only_refuses_a_frame_that_is_not_an_evaluation_row(tmp_path):
    pytest.importorskip("torch")
    cmd = _two_evaluation_frames(tmp_path)
    result = subprocess.run(
        [*cmd, "--steps", "1", "--only", "A_001"],
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode != 0 and "not an evaluation frame" in result.stderr
    assert not (tmp_path / "out").exists()


def test_train_limit_uses_only_the_first_training_rows(tmp_path):
    pytest.importorskip("torch")
    data = tmp_path / "data"
    data.mkdir()
    grid = np.indices((8, 40, 40))
    raw = (sum((grid[i] - v) ** 2 for i, v in enumerate((4, 20, 20))) < 100).astype(
        np.uint16
    )
    rows = []
    for name, split in (
        ("A_001", "train"),
        ("B_001", "train"),
        ("C_001", "train"),
        ("D_001", "evaluation"),
    ):
        rows.append({"frame": name, "group": name[0], "split": split})
        for kind, array in (("image", raw * 200), ("masks", raw)):
            np.save(data / f"{name}.{kind}.npy", array, allow_pickle=False)
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({"rows": rows}))
    cmd = [
        sys.executable,
        str(ROOT / "scripts/segmenter_pilot.py"),
        "--manifest",
        str(manifest),
        "--data",
        str(data),
        "--output",
        str(tmp_path / "out"),
    ]
    subprocess.run(
        [
            *cmd,
            "--steps",
            "2",
            "--width",
            "4",
            "--patch",
            "8",
            "16",
            "16",
            "--train-limit",
            "2",
        ],
        check=True,
        timeout=45,
    )
    receipt = json.loads((tmp_path / "out/segmenter.json").read_text())
    assert receipt["train_frames"] == ["A_001", "B_001"]
    bad = subprocess.run(
        [*cmd[:-1], str(tmp_path / "out2"), "--train-limit", "0"],
        capture_output=True,
        timeout=45,
    )
    assert bad.returncode != 0
