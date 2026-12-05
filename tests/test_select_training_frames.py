import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "select_training_frames", ROOT / "scripts/select_training_frames.py"
)
assert SPEC and SPEC.loader
select = importlib.util.module_from_spec(SPEC)
sys.modules["select_training_frames"] = select
SPEC.loader.exec_module(select)


def _entries(frame, image, masks, offset, compressed):
    def member(role, kind, size, at):
        return {
            f"{frame}/{kind}/{frame}_{role}_0001.npy": {
                "size": size,
                "compressed": compressed,
                "crc32": f"{at:08x}",
                "header_offset": at,
            }
        }

    return {
        **member("image", "images", image, offset),
        **member("masks", "masks", masks, offset + 1),
    }


def _inventory(series, compressed=100):
    """series -> (image bytes, mask bytes, frame count)."""
    groups, entries, offset = {}, {}, 0
    for name, (image, masks, count) in series.items():
        groups[name] = [f"{name}_{n:03d}" for n in range(1, count + 1)]
        for frame in groups[name]:
            offset += 100
            entries.update(_entries(frame, image, masks, offset, compressed))
    return {"train": {"groups": groups, "entries": entries}}


def _manifest(used_train, held_out):
    def row(frame, group, split):
        return {
            "frame": frame,
            "group": group,
            "split": split,
            "source": "archive",
            "members": {},
        }

    rows = [row(f, g, "train") for f, g in used_train]
    rows += [row(f, g, "evaluation") for f, g in held_out]
    return {"archive": {"url": "https://example.test/a.zip"}, "rows": rows}


SERIES = {
    "A": (1000, 500, 9),  # trainable, one frame already used
    "B": (1000, 500, 3),  # same group as A
    "C": (2000, 1000, 8),  # trainable
    "H": (3000, 1500, 6),  # held-out group: never selected
    "S": (4000, 2000, 1),  # trainable, a single frame
}


def _setup(compressed=100):
    inventory = _inventory(SERIES, compressed)
    manifest = _manifest(
        used_train=[("A_001", "raw-1000-500")],
        held_out=[("H_003", "raw-3000-1500")],
    )
    return inventory, manifest


def _frames(batches):
    return [row["frame"] for batch in batches for row in batch]


def test_spreads_frames_across_each_series_and_skips_used_and_held_out():
    inventory, manifest = _setup()
    batches = select.select_training(inventory, manifest, per_series=2)
    chosen = _frames(batches)
    assert "A_001" not in chosen
    assert not [f for f in chosen if f.startswith("H_")]
    by_series = {}
    for frame in chosen:
        by_series.setdefault(frame.split("_")[0], []).append(frame)
    # Eight frames remain in A (A_001 is used): the middle of each half.
    assert by_series["A"] == ["A_004", "A_008"]
    assert by_series["C"] == ["C_003", "C_007"]
    assert by_series["B"] == ["B_001", "B_003"]
    assert by_series["S"] == ["S_001"]


def test_rows_are_archive_training_rows_with_a_group_and_members():
    inventory, manifest = _setup()
    row = select.select_training(inventory, manifest, per_series=1)[0][0]
    assert row["split"] == "train" and row["source"] == "archive"
    assert row["group"].startswith("raw-")
    member = row["members"]["image"]
    assert member["name"] == f"{row['frame']}/images/{row['frame']}_image_0001.npy"


def test_batches_stay_under_the_byte_cap_and_hold_every_frame_once():
    inventory, manifest = _setup(compressed=100)
    batches = select.select_training(inventory, manifest, per_series=2, batch_bytes=450)
    assert len(batches) > 1
    for batch in batches:
        total = sum(
            member["compressed"] for row in batch for member in row["members"].values()
        )
        assert total <= 450
    chosen = _frames(batches)
    assert len(chosen) == len(set(chosen))


def test_a_frame_larger_than_the_cap_is_refused():
    inventory, manifest = _setup(compressed=100)
    with pytest.raises(ValueError, match="larger than the batch cap"):
        select.select_training(inventory, manifest, per_series=1, batch_bytes=150)


def test_refuses_when_nothing_is_eligible():
    inventory = _inventory({"H": (3000, 1500, 4)})
    manifest = _manifest([], [("H_001", "raw-3000-1500")])
    with pytest.raises(ValueError, match="no trainable frame"):
        select.select_training(inventory, manifest, per_series=2)


def test_combined_manifest_keeps_earlier_rows_first_and_adds_the_new_rows():
    inventory, manifest = _setup()
    built = select.build(inventory, manifest, per_series=2)
    combined, fetches = built["combined"], built["fetches"]
    assert combined["rows"][: len(manifest["rows"])] == manifest["rows"]
    added = [row["frame"] for row in combined["rows"][len(manifest["rows"]) :]]
    assert added == _frames([f["rows"] for f in fetches])
    assert all(f["archive"] == manifest["archive"] for f in fetches)
    groups = {"train": set(), "evaluation": set()}
    for row in combined["rows"]:
        groups[row["split"]].add(row["group"])
    assert not groups["train"] & groups["evaluation"]


def test_command_line_writes_files_and_refuses_to_overwrite(tmp_path):
    inventory, manifest = _setup()
    (tmp_path / "inventory.json").write_text(json.dumps(inventory))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    command = [
        sys.executable,
        str(ROOT / "scripts/select_training_frames.py"),
        "--inventory",
        str(tmp_path / "inventory.json"),
        "--manifest",
        str(tmp_path / "manifest.json"),
        "--per-series",
        "2",
        "--output",
        str(tmp_path / "combined.json"),
        "--fetch-prefix",
        str(tmp_path / "fetch"),
    ]
    first = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert first.returncode == 0, first.stderr[-400:]
    assert (tmp_path / "fetch-1.json").exists()
    assert "frames" in first.stdout
    again = subprocess.run(command, capture_output=True, timeout=60)
    assert again.returncode != 0


VALIDATION = "raw-2000-1000"  # series C in the fixture


def _with_validation():
    inventory, manifest = _setup()
    return (
        inventory,
        manifest,
        select.build(inventory, manifest, per_series=2, validation_groups=[VALIDATION]),
    )


def test_validation_group_gets_one_evaluation_row_and_leaves_the_training_pool():
    _, manifest, built = _with_validation()
    added = built["combined"]["rows"][len(manifest["rows"]) :]
    validation = [r for r in added if r["split"] == "evaluation"]
    training = [r for r in added if r["split"] == "train"]
    assert [r["frame"] for r in validation] == ["C_005"]  # the middle of eight
    assert validation[0]["group"] == VALIDATION
    assert not [r for r in training if r["group"] == VALIDATION]
    fetched = [row["frame"] for f in built["fetches"] for row in f["rows"]]
    assert "C_005" in fetched and len(fetched) == len(set(fetched))


def test_selection_manifest_has_no_test_frames_and_final_has_no_validation_frames():
    _, manifest, built = _with_validation()
    selection, final = built["selection"], built["final"]
    evaluation = [r["frame"] for r in selection["rows"] if r["split"] == "evaluation"]
    assert evaluation == ["H_003", "C_005"]  # first held-out frame, then validation
    train_frames = {r["frame"] for r in selection["rows"] if r["split"] == "train"}
    assert train_frames == {r["frame"] for r in final["rows"] if r["split"] == "train"}
    assert "C_005" not in {r["frame"] for r in final["rows"]}
    assert final["rows"][: len(manifest["rows"])] == manifest["rows"]


def test_unknown_or_held_out_validation_groups_are_refused():
    inventory, manifest = _setup()
    with pytest.raises(ValueError, match="not in the archive index"):
        select.build(inventory, manifest, validation_groups=["raw-9-9"])
    with pytest.raises(ValueError, match="already held out"):
        select.build(inventory, manifest, validation_groups=["raw-3000-1500"])


def test_command_line_writes_selection_and_final_manifests(tmp_path):
    inventory, manifest = _setup()
    (tmp_path / "inventory.json").write_text(json.dumps(inventory))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/select_training_frames.py"),
            "--inventory",
            str(tmp_path / "inventory.json"),
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--validation-group",
            VALIDATION,
            "--output",
            str(tmp_path / "combined.json"),
            "--selection-output",
            str(tmp_path / "selection.json"),
            "--final-output",
            str(tmp_path / "final.json"),
            "--fetch-prefix",
            str(tmp_path / "fetch"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr[-400:]
    for name in ("combined", "selection", "final", "fetch-1"):
        assert (tmp_path / f"{name}.json").exists(), name
