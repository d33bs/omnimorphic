"""Calibrated, change-local evidence in the runnable prototype."""

import json

import numpy as np
import pytest

from omnimorphic import Omnimorphic
from omnimorphic.calibrate import load_calibration
from omnimorphic.cli import trigger

SPACING = (1.0, 1.0, 1.0)


def _volume():
    """Two real blocks and a third, in the supplied labels only, with no signal."""
    image = np.zeros((5, 9, 27), np.float32)
    image[1:4, 2:7, 2:7] = 1.0
    image[1:4, 2:7, 10:15] = 1.0
    labels = np.zeros(image.shape, np.uint32)
    labels[1:4, 2:7, 2:7] = 1
    labels[1:4, 2:7, 10:15] = 2
    labels[1:4, 2:7, 20:25] = 3
    return image, labels


class SharpBundle:
    """A stand-in for learned weights with a perfect sharp renderer."""

    device = "cpu"

    def render(self, labels, spacing):
        return (labels > 0).astype(np.float32)

    def score(self, method, region, image, spacing):
        zeros = [0.0] * len(region.candidates)
        return zeros, zeros


def _remaining(result):
    return {int(v) for v in np.unique(result.labels) if v}


@pytest.mark.parametrize("method", ["analytic-local", "observation"])
def test_change_local_methods_delete_the_unsupported_object(method):
    image, labels = _volume()
    model = Omnimorphic(
        method=method,
        threshold=0.0,
        ambiguity_margin=0.0,
        bundle=SharpBundle() if method == "observation" else None,
    )
    result = model.predict(image, voxel_size_um=SPACING, initial_labels=labels)
    assert _remaining(result) == {1, 2}


def test_observation_method_needs_learned_weights():
    with pytest.raises(ValueError, match="weights"):
        Omnimorphic(method="observation")


def test_an_action_bias_can_block_an_edit_the_evidence_would_take():
    image, labels = _volume()
    kwargs = {"method": "analytic-local", "threshold": 0.0, "ambiguity_margin": 0.0}
    plain = Omnimorphic(**kwargs).predict(
        image, voxel_size_um=SPACING, initial_labels=labels
    )
    blocked = Omnimorphic(**kwargs, action_bias={"delete": -5.0}).predict(
        image, voxel_size_um=SPACING, initial_labels=labels
    )
    assert 3 not in _remaining(plain) and 3 in _remaining(blocked)
    assert blocked.provenance["config"]["action_bias"]["delete"] == -5.0


@pytest.mark.parametrize(
    "bad", [{"keep": 0.1}, {"delete": float("nan")}, {"delete": float("inf")}]
)
def test_action_bias_must_be_finite_and_cannot_shift_keep(bad):
    with pytest.raises(ValueError, match="action_bias"):
        Omnimorphic(action_bias=bad)


def test_default_runs_record_no_action_bias():
    image, labels = _volume()
    result = Omnimorphic().predict(image, voxel_size_um=SPACING, initial_labels=labels)
    assert result.provenance["config"]["action_bias"] == {}


def _settings():
    return {"threshold": 0.0, "ambiguity_margin": 0.05, "action_bias": {"delete": 0.1}}


def test_load_calibration_reads_plain_settings(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(_settings()))
    assert load_calibration(path) == _settings()


def test_load_calibration_reads_one_method_from_a_benchmark_report(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"settings": {"E8": _settings(), "E0x": {}}}))
    assert load_calibration(path, method="E8") == _settings()
    with pytest.raises(ValueError, match="method"):
        load_calibration(path)
    with pytest.raises(ValueError, match="E9"):
        load_calibration(path, method="E9")


@pytest.mark.parametrize(
    "bad",
    [
        {"threshold": 0.0},
        {"threshold": "x", "ambiguity_margin": 0.0},
        {"threshold": 0.0, "ambiguity_margin": 0.0, "action_bias": {"keep": 1.0}},
        {"threshold": 0.0, "ambiguity_margin": 0.0, "action_bias": []},
    ],
)
def test_load_calibration_rejects_malformed_settings(tmp_path, bad):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_calibration(path)


def test_segment_cli_uses_a_calibration_file_and_records_it(tmp_path):
    image, labels = _volume()
    np.save(tmp_path / "image.npy", image)
    np.save(tmp_path / "labels.npy", labels)
    (tmp_path / "c.json").write_text(
        json.dumps(
            {"threshold": 0.0, "ambiguity_margin": 0.0, "action_bias": {"delete": -5.0}}
        )
    )
    output = tmp_path / "out"
    trigger(
        [
            "segment",
            "--image",
            str(tmp_path / "image.npy"),
            "--initial-labels",
            str(tmp_path / "labels.npy"),
            "--voxel-size-um",
            "1",
            "1",
            "1",
            "--method",
            "analytic-local",
            "--calibration",
            str(tmp_path / "c.json"),
            "--output",
            str(output),
        ]
    )
    config = json.loads((output / "run.json").read_text())["config"]
    assert config["method"] == "analytic-local"
    assert config["action_bias"] == {"delete": -5.0}
    assert config["ambiguity_margin"] == 0.0


def test_segment_cli_refuses_a_calibration_with_explicit_gate_options(tmp_path):
    image, _ = _volume()
    np.save(tmp_path / "image.npy", image)
    (tmp_path / "c.json").write_text(json.dumps(_settings()))
    with pytest.raises(SystemExit):
        trigger(
            [
                "segment",
                "--image",
                str(tmp_path / "image.npy"),
                "--calibration",
                str(tmp_path / "c.json"),
                "--threshold",
                "0.1",
                "--output",
                str(tmp_path / "out"),
            ]
        )
