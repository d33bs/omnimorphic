import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from omnimorphic.candidates import generate_candidates
from omnimorphic.metrics import instance_metrics

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "diff_variants_wide", ROOT / "scripts/diff_variants_wide.py"
)
dv = importlib.util.module_from_spec(spec)
sys.modules["diff_variants_wide"] = dv
spec.loader.exec_module(dv)

FRAME = "T_001"
SPACING = (1.0, 1.0, 1.0)


def _frame():
    reference = np.zeros((5, 9, 27), np.uint32)
    reference[1:4, 2:7, 2:7] = 1
    reference[1:4, 2:7, 10:15] = 2
    initial = reference.copy()
    initial[1:4, 2:7, 20:25] = 3  # not in the reference: deleting it is right
    return reference, initial


def _records(initial, take_delete_scores):
    """One record per region. Delete of the false positive scores high in E8."""
    out = []
    for region in generate_candidates(initial, SPACING):
        candidates = []
        for c in region.candidates:
            wrong = region.region_id == "r3"
            gain = 0.4 if (c.action == "delete" and wrong) else -0.3
            gain = 0.0 if c.action == "keep" else gain
            scores = dict.fromkeys(
                ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"), 0.0
            )
            scores["E8"] = gain if take_delete_scores else -1.0
            scores["E5"] = 1.0 if (c.action == "delete" and wrong) else 0.0
            candidates.append(
                {"id": c.hypothesis_id, "action": c.action, "scores": scores}
            )
        out.append(
            {
                "split": "test",
                "image_id": FRAME,
                "region_id": region.region_id,
                "candidates": candidates,
            }
        )
    return out


def _report(reference, initial, records, bias):
    """A benchmark-shaped report whose per-frame PQs match the replay."""
    gate = {"threshold": 0.0, "ambiguity_margin": 0.0}
    settings = {m: dict(gate) for m in ("E4", "E5", "E6", "E8")}
    if bias:
        settings["E8"]["action_bias"] = {"delete": 0.0}
    regions = generate_candidates(initial, SPACING)
    from omnimorphic.refine import select_candidates

    methods = {"E0": initial}
    for m in ("E4", "E5", "E6", "E8"):
        scores = {c["id"]: c["scores"][m] for r in records for c in r["candidates"]}
        methods[m] = select_candidates(initial, regions, scores, **settings[m]).labels
    return {
        "settings": settings,
        "test": {
            "methods": {
                m: {
                    "images": [
                        {
                            "image_id": FRAME,
                            "pq": instance_metrics(reference, labels)["pq"],
                        }
                    ]
                }
                for m, labels in methods.items()
            }
        },
    }


def _inputs(take=True):
    reference, initial = _frame()
    records = _records(initial, take)
    calibrated = _report(reference, initial, records, bias=True)
    uncalibrated = _report(reference, initial, records, bias=False)
    return reference, initial, records, calibrated, uncalibrated


def test_replay_reproduces_each_variant_and_reports_what_changed():
    reference, initial, records, calibrated, uncalibrated = _inputs()
    result = dv.replay(
        initial, reference, SPACING, FRAME, records, calibrated, uncalibrated, "E8"
    )
    assert set(result["variants"]) == {
        "calibrated",
        "uncalibrated",
        "learned_scorer",
        "oracle",
    }
    calibrated_labels = result["labels"]["calibrated"]
    assert 3 not in np.unique(calibrated_labels) and {1, 2} <= set(
        np.unique(calibrated_labels)
    )
    assert result["initial_pq"] == pytest.approx(
        instance_metrics(reference, initial)["pq"]
    )
    info = result["variants"]["calibrated"]
    assert info["pq"] > result["initial_pq"]
    assert info["pq"] == pytest.approx(info["recorded_pq"])
    assert info["diff_full_frame"]["removed"] > 0


def test_a_scorer_that_edits_nothing_is_shown_as_no_edits():
    reference, initial, records, calibrated, uncalibrated = _inputs()
    result = dv.replay(
        initial, reference, SPACING, FRAME, records, calibrated, uncalibrated, "E8"
    )
    assert result["variants"]["learned_scorer"]["diff_full_frame"]["changed"] == 0


def test_replay_stops_when_a_variant_does_not_reproduce_the_recorded_pq():
    reference, initial, records, calibrated, uncalibrated = _inputs()
    calibrated["test"]["methods"]["E8"]["images"][0]["pq"] += 0.01
    with pytest.raises(ValueError, match="calibrated"):
        dv.replay(
            initial, reference, SPACING, FRAME, records, calibrated, uncalibrated, "E8"
        )


def test_replay_stops_when_recorded_candidates_do_not_match_the_baseline():
    reference, initial, records, calibrated, uncalibrated = _inputs()
    records = [r for r in records if r["region_id"] != "r3"]
    with pytest.raises(ValueError, match="candidates"):
        dv.replay(
            initial, reference, SPACING, FRAME, records, calibrated, uncalibrated, "E8"
        )


def test_crop_box_covers_every_changed_voxel_with_a_margin_inside_the_volume():
    changed = np.zeros((10, 40, 50), bool)
    changed[4:6, 10:12, 20:30] = True
    box = dv.crop_box([changed], margin=3)
    assert box == (slice(1, 9), slice(7, 15), slice(17, 33))
    edge = np.zeros((10, 40, 50), bool)
    edge[0, 0, 0] = True
    assert dv.crop_box([edge], margin=3) == (slice(0, 4), slice(0, 4), slice(0, 4))
    with pytest.raises(ValueError, match="no edits"):
        dv.crop_box([np.zeros((3, 3, 3), bool)], margin=1)


def test_command_line_writes_cropped_arrays_and_a_summary(tmp_path):
    reference, initial, records, calibrated, uncalibrated = _inputs()
    image = (reference > 0).astype(np.uint16) * 100
    for name, array in (
        ("image", image),
        ("reference", reference),
        ("baseline", initial),
    ):
        np.save(tmp_path / f"{name}.npy", array)
    for name, payload in (
        ("records", records),
        ("calibrated", calibrated),
        ("uncalibrated", uncalibrated),
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(payload))
    out = tmp_path / "variants"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/diff_variants_wide.py"),
            "--frame",
            FRAME,
            "--image",
            str(tmp_path / "image.npy"),
            "--reference",
            str(tmp_path / "reference.npy"),
            "--baseline",
            str(tmp_path / "baseline.npy"),
            "--records",
            str(tmp_path / "records.json"),
            "--calibrated",
            str(tmp_path / "calibrated.json"),
            "--uncalibrated",
            str(tmp_path / "uncalibrated.json"),
            "--method",
            "E8",
            "--voxel-size-um",
            "1",
            "1",
            "1",
            "--margin",
            "2",
            "--output",
            str(out),
        ],
        check=True,
        timeout=120,
    )
    meta = json.loads((out / f"{FRAME}-variants.json").read_text())
    data = np.load(out / f"{FRAME}-variants.npz")
    assert meta["frame"] == FRAME and meta["shape_zyx"] == list(data["initial"].shape)
    assert meta["shape_zyx"][2] < 27  # cropped
    assert {"image", "initial", "calibrated", "uncalibrated", "learned_scorer"} <= set(
        data.files
    )
    # The oracle uses the answer, so it is verified and reported but never drawn.
    assert "oracle" not in data.files and "oracle" not in meta["variants"]
    assert meta["oracle_pq"] >= meta["variants"]["calibrated"]["pq"]
    assert meta["variants"]["calibrated"]["label"]
    for key in meta["variants"]:
        assert (
            meta["variants"][key]["diff"]["changed"]
            == meta["variants"][key]["diff_full_frame"]["changed"]
        )  # the crop covers every edit


def test_a_second_calibrated_method_can_be_shown_alongside_the_first():
    reference, initial, records, calibrated, uncalibrated = _inputs()
    result = dv.replay(
        initial,
        reference,
        SPACING,
        FRAME,
        records,
        calibrated,
        uncalibrated,
        "E8",
        also="E6",
    )
    info = result["variants"]["also_calibrated"]
    assert info["method"] == "E6" and "E6" in info["label"]
    assert info["pq"] == pytest.approx(info["recorded_pq"])
    plain = dv.replay(
        initial, reference, SPACING, FRAME, records, calibrated, uncalibrated, "E8"
    )
    assert "also_calibrated" not in plain["variants"]


def test_learned_variants_name_their_scorer_set_and_analytic_ones_do_not():
    reference, initial, records, calibrated, uncalibrated = _inputs()
    result = dv.replay(
        initial,
        reference,
        SPACING,
        FRAME,
        records,
        calibrated,
        uncalibrated,
        "E8",
        also="E6",
        weights_label="9-frame scorers",
    )
    labels = {k: v["label"] for k, v in result["variants"].items()}
    assert "9-frame scorers" in labels["learned_scorer"]
    assert "9-frame scorers" in labels["also_calibrated"]
    assert "9-frame scorers" in labels["calibrated"]  # E8 is learned
    plain = dv.replay(
        initial,
        reference,
        SPACING,
        FRAME,
        records,
        calibrated,
        uncalibrated,
        "E8",
        weights_label="9-frame scorers",
    )
    assert "Reference oracle" in plain["variants"]["oracle"]["label"]
    assert "9-frame scorers" not in plain["variants"]["oracle"]["label"]
