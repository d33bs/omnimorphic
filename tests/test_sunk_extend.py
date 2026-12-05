import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
NODES = ["b300-135-019", "b300-137-137", "b300-unapproved"]


def _shims(tmp_path):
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
    return env, log


def _inputs(tmp_path):
    """Everything the launchers check for before they submit."""
    files = {
        "runtime/uv.lock": "lock",
        "staged/placeholder": "x",
        "prev/staged-input.sha256": "x",
        "prev/baselines/baselines.sha256": "x",
        "prev/baselines/scorer-eval.json": "{}",
        "prev/baselines/prediction.json": "{}",
        "segmenter/pilot/segmenter.safetensors": "x",
        "segmenter/data/F30_006.image.npy": "x",
        "weights.safetensors": "x",
        "frames.json": "{}",
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def _run_dir(tmp_path, prefix):
    run = tmp_path / f"{prefix}-test"
    run.mkdir()
    (run / "compute-uv.lock").write_text("lock")
    return run


def _extend_args(root, run, mode):
    return [
        "bash",
        str(ROOT / "scripts/submit-sunk-extend.sh"),
        mode,
        str(run),
        "cw-sup",
        "normal",
        str(root / "runtime"),
        str(root / "staged"),
        str(root / "prev"),
        str(root / "segmenter/pilot/segmenter.safetensors"),
        str(root / "weights.safetensors"),
    ]


def test_extend_launcher_submits_once_with_a_bounded_request(tmp_path):
    env, log = _shims(tmp_path)
    root = _inputs(tmp_path)
    run = _run_dir(tmp_path, "omni-extend")
    subprocess.run(
        _extend_args(root, run, "preflight"), env=env, check=True, timeout=10
    )
    subprocess.run(_extend_args(root, run, "submit"), env=env, check=True, timeout=10)
    second = subprocess.run(
        _extend_args(root, run, "submit"), env=env, timeout=10, capture_output=True
    )
    assert second.returncode != 0
    assert (run / "job-id.txt").read_text() == "123;test-cluster\n"
    dry, submit = log.read_text().splitlines()
    assert dry.startswith("--test-only ") and submit.startswith("--parsable ")
    assert dry.split()[1:] == submit.split()[1:]
    assert "--nodelist=b300-135-019,b300-137-137" in submit
    assert "--gres=gpu:b300:1" in submit and "--nodes=1-1" in submit
    assert "--time=02:00:00" in submit and "--mem=96G" in submit
    assert "sunk-extend.sh" in submit


@pytest.mark.parametrize(
    "missing",
    [
        "weights.safetensors",
        "prev/baselines/baselines.sha256",
        "prev/staged-input.sha256",
        "segmenter/pilot/segmenter.safetensors",
        "segmenter/data/F30_006.image.npy",
    ],
)
def test_extend_launcher_refuses_to_submit_when_an_input_is_missing(tmp_path, missing):
    env, log = _shims(tmp_path)
    root = _inputs(tmp_path)
    (root / missing).unlink()
    run = _run_dir(tmp_path, "omni-extend")
    result = subprocess.run(
        _extend_args(root, run, "submit"), env=env, timeout=10, capture_output=True
    )
    assert result.returncode != 0
    assert not log.exists() and not (run / "job-id.txt").exists()


@pytest.mark.parametrize("node", NODES)
def test_extend_batch_rejects_unapproved_nodes(tmp_path, node):
    missing = str(tmp_path / "missing")
    env = {**os.environ, "SLURM_JOB_ID": "123", "SLURMD_NODENAME": node}
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/sunk-extend.sh"), *[missing] * 6],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert (missing in result.stderr) == (node != "b300-unapproved")


def _eval_args(root, run, mode, walltime="08:00:00", memory="96G"):
    return [
        "bash",
        str(ROOT / "scripts/submit-sunk-scorer-eval.sh"),
        mode,
        str(run),
        "cw-sup",
        "normal",
        str(root / "runtime"),
        str(root / "prev"),
        str(root / "weights.safetensors"),
        str(root / "frames.json"),
        str(root / "segmenter/pilot/segmenter.safetensors"),
        walltime,
        memory,
    ]


def test_eval_launcher_uses_the_requested_walltime_and_memory(tmp_path):
    env, log = _shims(tmp_path)
    root = _inputs(tmp_path)
    run = _run_dir(tmp_path, "omni-scorer-eval")
    subprocess.run(_eval_args(root, run, "submit"), env=env, check=True, timeout=10)
    (submit,) = log.read_text().splitlines()
    assert "--time=08:00:00" in submit and "--mem=96G" in submit
    assert "--nodelist=b300-135-019,b300-137-137" in submit
    assert "sunk-scorer-eval.sh" in submit


@pytest.mark.parametrize(
    "missing",
    [
        "weights.safetensors",
        "frames.json",
        "prev/baselines/scorer-eval.json",
        "prev/baselines/prediction.json",
        "prev/baselines/baselines.sha256",
    ],
)
def test_eval_launcher_refuses_to_submit_when_the_readback_needs_a_missing_file(
    tmp_path, missing
):
    env, log = _shims(tmp_path)
    root = _inputs(tmp_path)
    (root / missing).unlink()
    run = _run_dir(tmp_path, "omni-scorer-eval")
    result = subprocess.run(
        _eval_args(root, run, "submit"), env=env, timeout=10, capture_output=True
    )
    assert result.returncode != 0
    assert not log.exists() and not (run / "job-id.txt").exists()


@pytest.mark.parametrize("walltime,memory", [("8h", "96G"), ("08:00:00", "lots")])
def test_eval_launcher_rejects_malformed_limits(tmp_path, walltime, memory):
    env, log = _shims(tmp_path)
    root = _inputs(tmp_path)
    run = _run_dir(tmp_path, "omni-scorer-eval")
    result = subprocess.run(
        _eval_args(root, run, "submit", walltime, memory),
        env=env,
        timeout=10,
        capture_output=True,
    )
    assert result.returncode != 0 and not log.exists()


@pytest.mark.parametrize("node", NODES)
def test_eval_batch_rejects_unapproved_nodes(tmp_path, node):
    missing = str(tmp_path / "missing")
    env = {**os.environ, "SLURM_JOB_ID": "123", "SLURMD_NODENAME": node}
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/sunk-scorer-eval.sh"), *[missing] * 6],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert (missing in result.stderr) == (node != "b300-unapproved")
