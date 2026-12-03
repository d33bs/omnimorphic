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
