import json
import subprocess
import sys
from pathlib import Path

import pytest

from omnimorphic.compare import paired, summarize_runs

ROOT = Path(__file__).resolve().parents[1]


def _metrics(per_method, split="test", settings=None):
    methods = {
        name: {"pq": sum(values.values()) / len(values), "specimen_pq": values}
        for name, values in per_method.items()
    }
    return {"settings": settings or {}, split: {"methods": methods}}


def test_paired_difference_counts_improved_and_worse_specimens():
    result = paired({"a": 0.5, "b": 0.4, "c": 0.3}, {"a": 0.4, "b": 0.4, "c": 0.5})
    assert result["mean"] == pytest.approx((0.1 + 0.0 - 0.2) / 3)
    assert (result["improved"], result["same"], result["worse"]) == (1, 1, 1)
    assert result["n"] == 3 and len(result["bootstrap_95_ci"]) == 2


def test_paired_interval_needs_three_specimens_and_is_repeatable():
    short = paired({"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 0.0})
    assert short["bootstrap_95_ci"] is None
    many = ({str(i): i / 10 for i in range(6)}, {str(i): 0.1 for i in range(6)})
    assert paired(*many, seed=3) == paired(*many, seed=3)


def test_paired_refuses_mismatched_specimens():
    with pytest.raises(ValueError, match="same specimens"):
        paired({"a": 1.0}, {"b": 1.0})


def test_summary_reports_each_method_against_its_own_baseline_and_across_runs():
    plain = _metrics(
        {
            "E0": {"a": 0.3, "b": 0.3, "c": 0.3},
            "E3": {"a": 0.3, "b": 0.3, "c": 0.3},
            "E4": {"a": 0.3, "b": 0.3, "c": 0.3},
        }
    )
    calibrated = _metrics(
        {
            "E0": {"a": 0.3, "b": 0.3, "c": 0.3},
            "E3": {"a": 0.4, "b": 0.35, "c": 0.3},
            "E4": {"a": 0.3, "b": 0.3, "c": 0.3},
        }
    )
    summary = summarize_runs({"plain": plain, "calibrated": calibrated})
    row = summary["calibrated"]["E3"]
    assert row["pq"] == pytest.approx(0.35)
    assert row["vs_E0"]["mean"] == pytest.approx(0.05)
    assert row["vs_E0"]["improved"] == 2
    assert summary["plain"]["E3"]["vs_E0"]["mean"] == 0.0
    cross = summary["calibrated"]["E3"]["vs_plain_same_method"]
    assert cross["mean"] == pytest.approx(0.05)
    assert "vs_plain_same_method" not in summary["plain"]["E3"]
    assert "vs_E0" not in summary["calibrated"]["E0"]


def test_summary_can_read_the_validation_split_and_rejects_unknown_ones():
    run = _metrics({"E0": {"a": 0.2}}, split="validation")
    assert summarize_runs({"r": run}, split="validation")["r"]["E0"]["pq"] == 0.2
    with pytest.raises(ValueError, match="split"):
        summarize_runs({"r": run}, split="train")


def test_command_line_writes_a_new_summary_and_refuses_to_overwrite(tmp_path):
    run = _metrics(
        {"E0": {"a": 0.3, "b": 0.3, "c": 0.3}, "E3": {"a": 0.4, "b": 0.4, "c": 0.4}}
    )
    path = tmp_path / "m.json"
    path.write_text(json.dumps(run))
    out = tmp_path / "out.json"
    command = [
        sys.executable,
        str(ROOT / "scripts/compare_runs.py"),
        "--run",
        f"only={path}",
        "--output",
        str(out),
    ]
    subprocess.run(command, check=True, timeout=60)
    assert json.loads(out.read_text())["only"]["E3"]["vs_E0"]["improved"] == 3
    assert subprocess.run(command, capture_output=True, timeout=60).returncode != 0
