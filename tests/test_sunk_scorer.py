import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def test_scorer_launcher_submits_once_on_approved_nodes(tmp_path):
    run = tmp_path / "omni-scorer-test"
    run.mkdir()
    (run / "compute-uv.lock").write_text("example lock")
    (run / "uv.lock").write_text("example lock")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command, payload in {
        "sha256sum": "exit 0",
        "cmp": "exit 0",
        "sbatch": 'printf "%s\\n" "$*" >> "$FAKE_LOG"; printf "123;test-cluster\\n"',
    }.items():
        tool = bin_dir / command
        tool.write_text(f"#!/bin/sh\n{payload}\n")
        tool.chmod(0o700)
    log = tmp_path / "invocations"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_LOG": str(log),
    }
    prefix = ["bash", str(ROOT / "scripts/submit-sunk-scorer.sh")]
    empty = str(tmp_path / "any")
    subprocess.run(
        [*prefix, "preflight", str(run), "cw-sup", "normal", empty, empty, empty],
        env=env,
        check=True,
        timeout=10,
    )
    subprocess.run(
        [*prefix, "submit", str(run), "cw-sup", "normal", empty, empty, empty],
        env=env,
        check=True,
        timeout=10,
    )
    second = subprocess.run(
        [*prefix, "submit", str(run), "cw-sup", "normal", empty, empty, empty],
        env=env,
        timeout=10,
        capture_output=True,
    )
    assert second.returncode != 0
    assert (run / "job-id.txt").read_text() == "123;test-cluster\n"
    dry, submit = log.read_text().splitlines()
    assert dry.startswith("--test-only ") and submit.startswith("--parsable ")
    assert dry.split()[1:] == submit.split()[1:]
    assert "--nodelist=b300-135-019,b300-137-137" in submit
    assert "--nodes=1-1" in submit
    assert "--gres=gpu:b300:1" in submit
    assert "--mem=48G" in submit and "--time=01:00:00" in submit
    assert "sunk-scorer.sh" in submit


@pytest.mark.parametrize("node", ["b300-135-019", "b300-137-137", "b300-unapproved"])
def test_scorer_batch_rejects_unapproved_nodes(tmp_path, node):
    prefix = ["bash", str(ROOT / "scripts/sunk-scorer.sh")]
    missing = str(tmp_path / "missing")
    env = {**os.environ, "SLURM_JOB_ID": "123", "SLURMD_NODENAME": node}
    result = subprocess.run(
        [*prefix, missing, missing, missing, missing, missing],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    if node == "b300-unapproved":
        assert "approved B300 node" in result.stderr
    else:
        # The node guard passes, so the next refusal is the argument-count guard.
        assert "Pass: run staged-dir runtime staged-dir segmenter." in result.stderr


@pytest.mark.parametrize("node", ["b300-135-019", "b300-137-137"])
def test_scorer_batch_reports_the_next_missing_input_on_an_approved_node(
    tmp_path, node
):
    prefix = ["bash", str(ROOT / "scripts/sunk-scorer.sh")]
    missing = str(tmp_path / "missing")
    env = {**os.environ, "SLURM_JOB_ID": "123", "SLURMD_NODENAME": node}
    result = subprocess.run(
        [*prefix, missing, missing, missing, missing],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "run directory" in result.stderr
