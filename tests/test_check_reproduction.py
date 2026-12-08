import copy
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_document():
    methods = {m: {"pq": 0.1 * i} for i, m in enumerate(("E0", "E1", "E2"))}
    return {
        "settings": {"E1": {"threshold": 0.0, "ambiguity_margin": 0.05}},
        "validation": {"methods": copy.deepcopy(methods)},
        "test": {"methods": copy.deepcopy(methods)},
    }


def _check(tmp_path, rerun, *extra):
    (tmp_path / "a.json").write_text(json.dumps(_run_document()))
    (tmp_path / "b.json").write_text(json.dumps(rerun))
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/check_reproduction.py"),
            "--earlier",
            str(tmp_path / "a.json"),
            "--rerun",
            str(tmp_path / "b.json"),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_identical_runs_pass(tmp_path):
    assert _check(tmp_path, _run_document()).returncode == 0


def test_a_changed_score_fails_and_names_it(tmp_path):
    rerun = _run_document()
    rerun["test"]["methods"]["E2"]["pq"] += 0.01
    result = _check(tmp_path, rerun)
    assert result.returncode != 0 and "test E2" in result.stderr


def test_changed_settings_fail(tmp_path):
    rerun = _run_document()
    rerun["settings"]["E1"]["ambiguity_margin"] = 0.1
    result = _check(tmp_path, rerun)
    assert result.returncode != 0 and "settings differ" in result.stderr


def _with_extra_method(name="E9"):
    rerun = _run_document()
    rerun["settings"][name] = {"threshold": 0.0, "ambiguity_margin": 0.0}
    for role in ("validation", "test"):
        rerun[role]["methods"][name] = {"pq": 0.9}
    return rerun


def test_an_added_method_is_a_difference_unless_it_is_named_as_allowed(tmp_path):
    rerun = _with_extra_method()
    assert _check(tmp_path, rerun).returncode != 0
    allowed = _check(tmp_path, rerun, "--allow-extra", "E9")
    assert allowed.returncode == 0, allowed.stderr


def test_an_allowed_extra_method_does_not_hide_a_change_in_the_others(tmp_path):
    rerun = _with_extra_method()
    rerun["test"]["methods"]["E1"]["pq"] += 0.01
    result = _check(tmp_path, rerun, "--allow-extra", "E9")
    assert result.returncode != 0 and "test E1" in result.stderr


def test_allowing_a_method_that_the_rerun_lacks_is_an_error(tmp_path):
    result = _check(tmp_path, _run_document(), "--allow-extra", "E9")
    assert result.returncode != 0 and "E9 is not in the rerun" in result.stderr
