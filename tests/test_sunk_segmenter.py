import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def test_batch_rejects_an_unapproved_node_before_reading_files(tmp_path):
    prefix = ["bash", str(ROOT / "scripts/sunk-segmenter.sh")]
    not_present = str(tmp_path / "not-present")
    for node in ("b300-135-019", "b300-137-137", "b300-unapproved"):
        env = {**os.environ, "SLURM_JOB_ID": "123", "SLURMD_NODENAME": node}
        result = subprocess.run(
            [*prefix, not_present, not_present, not_present],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode != 0
        assert (not_present in result.stderr) == (node != "b300-unapproved")


@pytest.mark.parametrize(
    ("node", "job_id", "allowed"),
    [
        ("b300-135-019", "123", True),
        ("b300-137-137", "123", True),
        ("b300-unapproved", "123", False),
        ("b300-137-137", "", False),
    ],
)
def test_cuda_guard_accepts_only_approved_slurm_nodes(
    monkeypatch, node, job_id, allowed
):
    from omnimorphic import segmenter_pilot

    monkeypatch.setenv("SLURMD_NODENAME", node)
    monkeypatch.setenv("SLURM_JOB_ID", job_id)
    if allowed:
        segmenter_pilot.require_segmenter_sunk_cuda()
    else:
        with pytest.raises(RuntimeError, match="approved B300 node"):
            segmenter_pilot.require_segmenter_sunk_cuda()


def test_launcher_submits_once_on_named_node_and_keeps_cluster_suffix(tmp_path):
    run = tmp_path / "omni-segmenter-test"
    run.mkdir()
    (run / "compute-uv.lock").write_text("example lock")
    (run / "uv.lock").write_text("example lock")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command, payload in {
        "sha256sum": "exit 0",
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
    prefix = ["bash", str(ROOT / "scripts/submit-sunk-segmenter.sh")]
    parameters = [str(run), "cw-sup", "normal", str(run), str(run)]
    subprocess.run([*prefix, "preflight", *parameters], env=env, check=True, timeout=10)
    subprocess.run([*prefix, "submit", *parameters], env=env, check=True, timeout=10)
    repeated = subprocess.run(
        [*prefix, "submit", *parameters], env=env, timeout=10, capture_output=True
    )
    assert repeated.returncode != 0
    assert (run / "job-id.txt").read_text() == "123;test-cluster\n"
    dry, submit = log.read_text().splitlines()
    assert dry.startswith("--test-only ") and submit.startswith("--parsable ")
    assert dry.split()[1:] == submit.split()[1:]
    assert "--nodelist=b300-135-019,b300-137-137" in submit
    assert "--nodes=1-1" in submit and "--deadline" not in submit
    assert "--gres=gpu:b300:1" in submit
    assert "--mem=48G" in submit and "--time=00:30:00" in submit
