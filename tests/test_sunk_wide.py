import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
NODES = ["b300-135-019", "b300-137-137", "b300-unapproved"]
SCRIPT_ARGS = {
    "stage": 5,
    "candidates": 3,
    "final": 4,
    "predict": 4,
    "refit": 6,
    "scorer-smoke": 4,
    "diagnose": 7,
    "calibrate": 5,
    "validation3": 6,
    "boundary": 5,
}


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


def _run_dir(tmp_path, name="omni-wide-test"):
    run = tmp_path / name
    (run / "scripts").mkdir(parents=True)
    (run / "compute-uv.lock").write_text("lock")
    (run / "scripts/sunk-wide-candidates.sh").write_text("#!/bin/bash\n")
    return run


def _launch(tmp_path, run, mode="submit", walltime="02:00:00", memory="96G", *rest):
    script = rest[0] if rest else "sunk-wide-candidates.sh"
    extra = rest[1:] if rest else [str(tmp_path / "stage")]
    return [
        "bash",
        str(ROOT / "scripts/submit-sunk-wide.sh"),
        mode,
        str(run),
        "cw-sup",
        "normal",
        str(tmp_path / "runtime"),
        walltime,
        memory,
        script,
        *extra,
    ]


def test_launcher_submits_once_with_the_requested_limits(tmp_path):
    env, log = _shims(tmp_path)
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime/uv.lock").write_text("lock")
    run = _run_dir(tmp_path)
    subprocess.run(_launch(tmp_path, run, "preflight"), env=env, check=True, timeout=10)
    subprocess.run(_launch(tmp_path, run), env=env, check=True, timeout=10)
    second = subprocess.run(
        _launch(tmp_path, run), env=env, timeout=10, capture_output=True
    )
    assert second.returncode != 0
    assert (run / "job-id.txt").read_text() == "123;test-cluster\n"
    dry, submit = log.read_text().splitlines()
    assert dry.startswith("--test-only ") and submit.startswith("--parsable ")
    assert dry.split()[1:] == submit.split()[1:]
    assert "--nodelist=b300-135-019,b300-137-137" in submit
    assert "--gres=gpu:b300:1" in submit and "--nodes=1-1" in submit
    assert "--time=02:00:00" in submit and "--mem=96G" in submit
    assert f"{run}/scripts/sunk-wide-candidates.sh {run} " in submit
    assert submit.endswith(str(tmp_path / "stage"))


@pytest.mark.parametrize(
    "bad",
    [
        {"walltime": "2h"},
        {"memory": "lots"},
        {"mode": "launch"},
        {"script": "../evil.sh"},
        {"script": "sunk-wide-missing.sh"},
        {"script": "sunk-wide-candidates.sh", "arg": "a;rm"},
        {"script": "sunk-wide-candidates.sh", "arg": "two words"},
    ],
)
def test_launcher_refuses_malformed_or_unknown_requests(tmp_path, bad):
    env, log = _shims(tmp_path)
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime/uv.lock").write_text("lock")
    run = _run_dir(tmp_path)
    script = bad.get("script", "sunk-wide-candidates.sh")
    result = subprocess.run(
        _launch(
            tmp_path,
            run,
            bad.get("mode", "submit"),
            bad.get("walltime", "02:00:00"),
            bad.get("memory", "96G"),
            script,
            bad.get("arg", str(tmp_path / "stage")),
        ),
        env=env,
        timeout=10,
        capture_output=True,
    )
    assert result.returncode != 0
    assert not log.exists() and not (run / "job-id.txt").exists()


def test_launcher_refuses_a_run_directory_with_the_wrong_name(tmp_path):
    env, log = _shims(tmp_path)
    (tmp_path / "runtime").mkdir()
    run = _run_dir(tmp_path, "omni-other-test")
    result = subprocess.run(
        _launch(tmp_path, run), env=env, timeout=10, capture_output=True
    )
    assert result.returncode != 0 and not log.exists()


@pytest.mark.parametrize("which", sorted(SCRIPT_ARGS))
@pytest.mark.parametrize("node", NODES)
def test_job_scripts_reject_unapproved_nodes(tmp_path, which, node):
    missing = str(tmp_path / "missing")
    env = {**os.environ, "SLURM_JOB_ID": "123", "SLURMD_NODENAME": node}
    result = subprocess.run(
        [
            "bash",
            str(ROOT / f"scripts/sunk-wide-{which}.sh"),
            *[missing] * SCRIPT_ARGS[which],
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert (missing in result.stderr) == (node != "b300-unapproved")


@pytest.mark.parametrize("which", sorted(SCRIPT_ARGS))
def test_job_scripts_refuse_to_run_outside_an_allocation(tmp_path, which):
    env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_ID"}
    result = subprocess.run(
        ["bash", str(ROOT / f"scripts/sunk-wide-{which}.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0 and "Slurm allocation" in result.stderr


def test_launcher_accepts_a_hyphenated_job_script_name(tmp_path):
    env, log = _shims(tmp_path)
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime/uv.lock").write_text("lock")
    run = _run_dir(tmp_path)
    (run / "scripts/sunk-wide-scorer-smoke.sh").write_text("#!/bin/bash\n")
    result = subprocess.run(
        _launch(
            tmp_path,
            run,
            "preflight",
            "00:20:00",
            "96G",
            "sunk-wide-scorer-smoke.sh",
            str(tmp_path / "stage"),
            "24",
        ),
        env=env,
        timeout=10,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr[-200:]
    assert "sunk-wide-scorer-smoke.sh" in log.read_text()


def test_refit_script_records_per_candidate_diagnostics():
    text = (ROOT / "scripts" / "sunk-wide-refit.sh").read_text()
    assert "--diagnostics scorer-records.json" in text
    assert "scorer-records.json" in text.split("sha256sum scorers.safetensors")[1]


def test_calibrate_script_checks_the_renderer_and_calibrates_on_validation_only():
    text = (ROOT / "scripts" / "sunk-wide-calibrate.sh").read_text()
    assert "renderer-check" in text and "--calibrate-actions" in text
    assert "--diagnostics" in text
    # Pairs of label and weights, each label a plain lowercase name.
    assert "^[a-z0-9-]+$" in text
    assert "sha256sum -c payload.sha256" in text


def test_calibrate_script_also_runs_the_uncalibrated_benchmark_on_the_same_frames():
    text = (ROOT / "scripts" / "sunk-wide-calibrate.sh").read_text()
    assert "metrics-$label.json" in text and "records-$label.json" in text
    assert "metrics-cal-$label.json" in text and "records-cal-$label.json" in text


def test_validation3_script_adds_two_validation_frames_then_calibrates():
    text = (ROOT / "scripts" / "sunk-wide-validation3.sh").read_text()
    assert "--validation M3_006" in text and "--validation F19_071" in text
    assert "docs/segmenter-pilot-inputs-wide.json" in text
    assert "sunk-wide-calibrate.sh" in text
    assert "sha256sum -c --quiet baselines.sha256" in text


def test_launcher_accepts_a_job_script_name_with_a_digit(tmp_path):
    env, log = _shims(tmp_path)
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime/uv.lock").write_text("lock")
    run = _run_dir(tmp_path)
    (run / "scripts/sunk-wide-validation3.sh").write_text("#!/bin/bash\n")
    result = subprocess.run(
        _launch(
            tmp_path,
            run,
            "preflight",
            "00:20:00",
            "96G",
            "sunk-wide-validation3.sh",
            str(tmp_path / "stage"),
        ),
        env=env,
        timeout=10,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr[-200:]
    assert "sunk-wide-validation3.sh" in log.read_text()


def test_boundary_script_runs_one_calibrated_benchmark_with_boundary_moves():
    text = (ROOT / "scripts" / "sunk-wide-boundary.sh").read_text()
    assert "--calibrate-actions" in text and "--boundary-offsets" in text
    assert "--boundary-diagnostics" in text and "--diagnostics" in text
    assert "metrics-boundary-$label.json" in text
    assert "^[a-z0-9-]+$" in text
    assert "sha256sum -c payload.sha256" in text
    assert "outputs.sha256" in text


def test_boundary_script_takes_a_single_label_and_weights_pair():
    text = (ROOT / "scripts" / "sunk-wide-boundary.sh").read_text()
    assert "[[ $# -eq 5 ]]" in text
