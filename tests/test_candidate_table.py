import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _candidate(tmp_path, name, pqs, objects=None):
    directory = tmp_path / name
    directory.mkdir()
    frames = [
        {
            "frame": f"V{i}_001",
            "baseline": {"pq": pq, "objects": (objects or [10] * len(pqs))[i]},
            "oracle": {"pq": pq + 0.1},
        }
        for i, pq in enumerate(pqs)
    ]
    (directory / "metrics.json").write_text(json.dumps({"frames": frames}))
    return directory


def _run(tmp_path, specs, extra=()):
    command = [
        sys.executable,
        str(ROOT / "scripts/candidate_table.py"),
        "--reference",
        "ref",
        "--output",
        str(tmp_path / "summary.json"),
        *extra,
    ]
    for label, directory, steps in specs:
        command += ["--candidate", f"{label}={directory}:{steps}"]
    return subprocess.run(command, capture_output=True, text=True, timeout=30)


def test_proceeds_when_the_best_wide_setting_beats_the_reference_by_the_margin(
    tmp_path,
):
    ref = _candidate(tmp_path, "ref", [0.0, 0.1, 0.0])  # mean 0.033
    low = _candidate(tmp_path, "low", [0.0, 0.1, 0.1])
    high = _candidate(tmp_path, "high", [0.2, 0.2, 0.1])  # mean 0.167
    result = _run(
        tmp_path, [("ref", ref, 500), ("low", low, 500), ("high", high, 2000)]
    )
    assert result.returncode == 0, result.stderr[-300:]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["best"] == "high" and summary["proceed"] is True
    assert summary["best_steps"] == 2000
    assert abs(summary["gain"] - (0.5 / 3 - 0.1 / 3)) < 1e-9
    assert "DECISION: proceed" in result.stdout


def test_stops_when_the_gain_is_below_the_margin(tmp_path):
    ref = _candidate(tmp_path, "ref", [0.10, 0.10, 0.10])
    near = _candidate(tmp_path, "near", [0.12, 0.12, 0.12])  # +0.02 < 0.05
    result = _run(tmp_path, [("ref", ref, 500), ("near", near, 2000)])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["proceed"] is False and "DECISION: stop" in result.stdout


def test_ties_go_to_the_setting_with_fewer_steps(tmp_path):
    ref = _candidate(tmp_path, "ref", [0.0, 0.0, 0.0])
    slow = _candidate(tmp_path, "slow", [0.2, 0.2, 0.2])
    fast = _candidate(tmp_path, "fast", [0.2, 0.2, 0.2])
    _run(tmp_path, [("ref", ref, 500), ("slow", slow, 6000), ("fast", fast, 2000)])
    assert json.loads((tmp_path / "summary.json").read_text())["best"] == "fast"


def test_the_reference_is_never_chosen_as_best(tmp_path):
    ref = _candidate(tmp_path, "ref", [0.5, 0.5, 0.5])
    worse = _candidate(tmp_path, "worse", [0.1, 0.1, 0.1])
    _run(tmp_path, [("ref", ref, 500), ("worse", worse, 2000)])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["best"] == "worse" and summary["proceed"] is False


def test_refuses_candidates_scored_on_different_frames(tmp_path):
    ref = _candidate(tmp_path, "ref", [0.1, 0.1, 0.1])
    other = _candidate(tmp_path, "other", [0.1, 0.1])
    result = _run(tmp_path, [("ref", ref, 500), ("other", other, 2000)])
    assert result.returncode != 0 and "same frames" in result.stderr


def test_refuses_a_missing_reference_and_an_existing_output(tmp_path):
    ref = _candidate(tmp_path, "ref", [0.1, 0.1, 0.1])
    cand = _candidate(tmp_path, "cand", [0.2, 0.2, 0.2])
    command = [
        sys.executable,
        str(ROOT / "scripts/candidate_table.py"),
        "--reference",
        "nothing",
        "--output",
        str(tmp_path / "summary.json"),
        "--candidate",
        f"cand={cand}:500",
        "--candidate",
        f"ref={ref}:500",
    ]
    assert subprocess.run(command, capture_output=True, timeout=30).returncode != 0
    assert _run(tmp_path, [("ref", ref, 500), ("cand", cand, 500)]).returncode == 0
    assert _run(tmp_path, [("ref", ref, 500), ("cand", cand, 500)]).returncode != 0
