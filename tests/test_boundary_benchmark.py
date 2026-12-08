import json
import sys
from types import MappingProxyType

import numpy as np
import pytest

from omnimorphic.benchmark import run_benchmark
from omnimorphic.render import AnalyticRenderer


class Bundle:
    """A stand-in for the learned models; only the shape of the calls matters here."""

    renderer_steps = 1
    scorer_steps = MappingProxyType({"direct": 1, "predictive": 1})

    def render(self, labels, spacing):
        return (labels > 0).astype(np.float32)

    def score(self, method, region, image, spacing):
        count = len(region.candidates)
        return [float(i) for i in range(count)], [0.0] * count


SPACING = (1.0, 1.0, 1.0)
SHAPE = (15, 128, 128)


def _disc(radius, z=(2, 13)):
    grid = np.indices(SHAPE)
    centre = SHAPE[1] // 2
    inside = (grid[1] - centre) ** 2 + (grid[2] - centre) ** 2 <= radius**2
    out = np.zeros(SHAPE, np.uint32)
    out[z[0] : z[1]][inside[z[0] : z[1]]] = 1
    return out


def _manifest(tmp_path, baseline_radius=11, true_radius=8, brightness=0.8):
    """One bright disc; the baseline's copy of it is too wide."""
    reference = _disc(true_radius)
    baseline = _disc(baseline_radius)
    image = (0.1 + brightness * AnalyticRenderer()(reference, SPACING)).astype(
        np.float32
    )
    rows = []
    for split in ("train", "validation", "test"):
        for kind, data in [
            ("image", image),
            ("labels", reference),
            ("baseline", baseline),
        ]:
            np.save(tmp_path / f"{split}-{kind}.npy", data)
        rows.append(
            {
                "image_id": split,
                "specimen_id": split,
                "split": split,
                "image": f"{split}-image.npy",
                "labels": f"{split}-labels.npy",
                "baseline": f"{split}-baseline.npy",
                "voxel_size_um": list(SPACING),
                "baseline_source": "manual",
                "baseline_exposed_specimens": [],
            }
        )
    path = tmp_path / "boundary.json"
    path.write_text(json.dumps({"rows": rows, "scientific": False}))
    return path


def _run(path, **kwargs):
    return run_benchmark(path, Bundle(), engineering_only=True, **kwargs)


def test_benchmark_imports_without_torch():
    import subprocess

    # A fresh interpreter that refuses to import torch mirrors the torch-free
    # CI job: collection there failed exactly here, at benchmark's import.
    code = (
        "import sys, importlib.abc\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'torch' or name.startswith('torch.'):\n"
        "            raise ModuleNotFoundError('torch is blocked', name=name)\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import omnimorphic.benchmark\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_boundary_method_is_absent_unless_requested(tmp_path):
    result = _run(_manifest(tmp_path))
    assert "E9" not in result["test"]["methods"]
    assert "E9" not in result["settings"]


def test_boundary_method_trims_an_oversized_object_and_beats_the_baseline(tmp_path):
    result = _run(_manifest(tmp_path), boundary_offsets=True)
    methods = result["test"]["methods"]
    assert methods["E9"]["pq"] > methods["E0"]["pq"]


def test_adding_the_boundary_method_changes_no_other_method(tmp_path):
    path = _manifest(tmp_path)
    plain = _run(path, calibrate_actions=True)
    extra = _run(path, calibrate_actions=True, boundary_offsets=True)
    for split in ("validation", "test"):
        for method in (f"E{i}" for i in range(9)):
            assert (
                extra[split]["methods"][method]["images"]
                == plain[split]["methods"][method]["images"]
            )
    for method in (f"E{i}" for i in range(1, 9)):
        assert extra["settings"][method] == plain["settings"][method]


def test_boundary_method_has_its_own_offsets_for_trim_and_extend_only_there(tmp_path):
    result = _run(_manifest(tmp_path), boundary_offsets=True, calibrate_actions=True)
    assert {"trim", "extend"} <= set(result["settings"]["E9"]["action_bias"])
    for method in (f"E{i}" for i in (1, 2, 3, 4, 6, 7, 8)):
        assert {"trim", "extend"}.isdisjoint(result["settings"][method]["action_bias"])


def test_boundary_diagnostics_list_the_extra_candidates_and_change_nothing(tmp_path):
    path = _manifest(tmp_path)
    records = []
    with_records = _run(path, boundary_offsets=True, boundary_diagnostics=records)
    without = _run(path, boundary_offsets=True)
    assert with_records["test"]["methods"] == without["test"]["methods"]
    test_records = [r for r in records if r["split"] == "test"]
    actions = {c["action"] for r in test_records for c in r["candidates"]}
    assert {"trim", "extend", "keep", "delete"} <= actions
    for record in test_records:
        for candidate in record["candidates"]:
            assert set(candidate["scores"]) == {"E9"}
            assert 0.0 <= candidate["truth_pq"] <= 1.0
    json.dumps(records, allow_nan=False)


def test_boundary_evidence_reads_the_unclipped_image(tmp_path):
    # The benchmark clips every image at its 99th percentile. A bright object
    # then saturates and its edge appears to move outward. With a correct
    # baseline boundary, no move should look better.
    path = _manifest(tmp_path, baseline_radius=8, true_radius=8, brightness=30.0)
    records = []
    _run(path, boundary_offsets=True, boundary_diagnostics=records)
    gaps = []
    for record in records:
        keep = record["candidates"][0]["scores"]["E9"]
        gaps += [
            c["scores"]["E9"] - keep
            for c in record["candidates"]
            if c["action"] in ("trim", "extend")
        ]
    assert gaps and max(gaps) <= 1e-6


def test_segment_boundary_exports_the_same_scores_and_decisions_as_e9(tmp_path):
    import pyarrow.parquet as pq
    import zarr

    from omnimorphic.cli import trigger
    from omnimorphic.data import prepare_image

    manifest = _manifest(tmp_path)
    records = []
    benchmark = _run(manifest, boundary_offsets=True, boundary_diagnostics=records)
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps(benchmark))
    output = tmp_path / "export"
    trigger(
        [
            "segment",
            "--method",
            "boundary",
            "--calibration",
            str(calibration),
            "--image",
            str(tmp_path / "test-image.npy"),
            "--initial-labels",
            str(tmp_path / "test-baseline.npy"),
            "--voxel-size-um",
            "1",
            "1",
            "1",
            "--evidence",
            "--output",
            str(output),
        ]
    )
    expected = {
        c["id"]: c
        for region in records
        if region["split"] == "test"
        for c in region["candidates"]
    }
    rows = pq.read_table(output / "hypotheses.parquet").to_pylist()
    assert {r["hypothesis_id"] for r in rows} == expected.keys()
    assert any(r["accepted"] and r["action"] == "trim" for r in rows)
    for row in rows:
        candidate = expected[row["hypothesis_id"]]
        assert row["raw_score"] == candidate["scores"]["E9"]
        decision = candidate["decisions"]["E9"]
        assert row["reason"] == (decision or "not_selected")
        if row["action"] != "keep":
            assert row["accepted"] == (decision == "accepted")
    run = json.loads((output / "run.json").read_text())
    assert run["config"]["analytic_renderer"] == benchmark["analytic_renderer"]
    image = np.load(tmp_path / "test-image.npy")
    normalized = prepare_image(image, voxel_size_um=SPACING)[1]
    evidence = zarr.open_group(output / "evidence.zarr", mode="r")
    for patch in evidence.groups():
        _, group = patch
        pred, residual = group["predicted_observation"][:], group["signed_residual"][:]
        roi = tuple(
            slice(i, i + n)
            for i, n in zip(group.attrs["offset_zyx"], pred.shape, strict=True)
        )
        np.testing.assert_allclose(pred + residual, normalized[roi], atol=1e-6)
    volume = zarr.open_group(output / "image.ome.zarr", mode="r")
    assert volume["labels/omnimorphic/0"].shape == image.shape


def test_frozen_benchmark_reproduces_test_metrics_without_loading_fit_volumes(tmp_path):
    path = _manifest(tmp_path)
    fitted = _run(path, boundary_offsets=True, calibrate_actions=True)
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(fitted))
    for split in ("train", "validation"):
        for file in tmp_path.glob(f"{split}-*.npy"):
            file.unlink()
    replay = _run(path, boundary_offsets=True, frozen_calibration=frozen)
    assert replay["validation"] is None
    assert replay["settings"] == fitted["settings"]
    assert replay["analytic_renderer"] == fitted["analytic_renderer"]
    assert replay["test"] == fitted["test"]


@pytest.mark.parametrize("malformed", ["missing method", "invalid renderer", "refit"])
def test_frozen_benchmark_refuses_to_fall_back_to_fitting(tmp_path, malformed):
    frozen = tmp_path / "frozen.json"
    settings = {f"E{i}": {"threshold": 0, "ambiguity_margin": 0} for i in range(1, 10)}
    renderer = {
        "foreground": 1.0,
        "background": 0.0,
        "sigma_um": 1.0,
        "fit_split": "train",
    }
    if malformed == "missing method":
        del settings["E9"]
    elif malformed == "invalid renderer":
        renderer["sigma_um"] = -1.0
    frozen.write_text(json.dumps({"settings": settings, "analytic_renderer": renderer}))
    with pytest.raises(ValueError, match="frozen"):
        _run(
            tmp_path / "must-not-be-opened.json",
            boundary_offsets=True,
            frozen_calibration=frozen,
            calibrate_actions=malformed == "refit",
        )
