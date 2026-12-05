import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "extend_segmenter_inputs", ROOT / "scripts/extend_segmenter_inputs.py"
)
assert SPEC and SPEC.loader
extend = importlib.util.module_from_spec(SPEC)
sys.modules["extend_segmenter_inputs"] = extend
SPEC.loader.exec_module(extend)


def _entries(frame: str, image: int, masks: int, offset: int) -> dict:
    def member(role, kind, size, at):
        return {
            f"{frame}/{kind}/{frame}_{role}_0001.npy": {
                "size": size,
                "compressed": size // 3,
                "crc32": f"{at:08x}",
                "header_offset": at,
            }
        }

    return {
        **member("image", "images", image, offset),
        **member("masks", "masks", masks, offset + 1),
    }


def _inventory(series: dict[str, tuple[int, int, int]]) -> dict:
    """series -> (image bytes, mask bytes, number of frames)."""
    groups, entries, offset = {}, {}, 0
    for name, (image, masks, count) in series.items():
        groups[name] = [f"{name}_{n:03d}" for n in range(1, count + 1)]
        for frame in groups[name]:
            offset += 100
            entries.update(_entries(frame, image, masks, offset))
    return {"train": {"groups": groups, "entries": entries}}


def _current(used_groups: dict[str, list[str]], exposed: list[str]) -> dict:
    rows = [
        {
            "frame": "U_001",
            "group": "raw-1000-500",
            "split": "train",
            "source": "archive",
        },
        {
            "frame": "E_001",
            "group": "raw-2000-1000",
            "split": "evaluation",
            "source": "archive",
        },
    ]
    return {
        "archive": {"url": "https://example.test/a.zip"},
        "selection_basis": {
            "group_series": used_groups,
            "exposed_series_excluded_from_evaluation": exposed,
        },
        "rows": rows,
    }


SERIES = {
    "U": (1000, 500, 4),  # used by the current manifest
    "E": (2000, 1000, 4),  # used by the current manifest
    "X": (3000, 1500, 5),  # holds an exposed series: never eligible
    "A": (4000, 2000, 5),  # fresh, largest series of its group
    "B": (4000, 2000, 3),  # same size pair as A, so the same group
    "C": (5000, 2500, 3),  # fresh, a second group
    "D": (6000, 3000, 2),  # unresolved link: never eligible
}


def _setup():
    inventory = _inventory(SERIES)
    current = _current({"raw-1000-500": ["U"], "raw-2000-1000": ["E"]}, exposed=["X"])
    return inventory, current


def test_picks_the_median_frame_of_the_largest_series_in_each_fresh_group():
    inventory, current = _setup()
    rows = extend.fresh_rows(inventory, current, unresolved=["D"])
    assert [row["frame"] for row in rows] == ["A_003", "C_002"]
    assert [row["group"] for row in rows] == ["raw-4000-2000", "raw-5000-2500"]
    assert all(
        row["split"] == "evaluation" and row["source"] == "archive" for row in rows
    )
    member = rows[0]["members"]["image"]
    assert (
        member["name"] == "A_003/images/A_003_image_0001.npy" and member["size"] == 4000
    )


def test_never_picks_used_exposed_or_unresolved_groups():
    inventory, current = _setup()
    chosen = {
        row["group"] for row in extend.fresh_rows(inventory, current, unresolved=["D"])
    }
    assert not chosen & {
        "raw-1000-500",
        "raw-2000-1000",
        "raw-3000-1500",
        "raw-6000-3000",
    }


def test_ties_between_series_go_to_the_alphabetically_first():
    inventory = _inventory(
        {
            "U": (1000, 500, 2),
            "E": (2000, 1000, 2),
            "M": (7000, 3500, 4),
            "N": (7000, 3500, 4),
        }
    )
    current = _current({"raw-1000-500": ["U"], "raw-2000-1000": ["E"]}, exposed=[])
    rows = extend.fresh_rows(inventory, current, unresolved=[])
    assert [row["frame"] for row in rows] == ["M_003"]


def test_extension_keeps_the_original_rows_first_and_unchanged(tmp_path):
    inventory, current = _setup()
    extended, fetch = extend.extend(inventory, current, unresolved=["D"])
    assert extended["rows"][: len(current["rows"])] == current["rows"]
    assert [row["frame"] for row in extended["rows"][-2:]] == ["A_003", "C_002"]
    assert extended["archive"] == current["archive"]
    assert (
        extended["selection_basis"]["group_series"]
        == current["selection_basis"]["group_series"]
    )
    assert [row["frame"] for row in fetch["rows"]] == ["A_003", "C_002"]
    assert fetch["archive"] == current["archive"]
    assert extended["selection_basis"]["extension"]["added_frames"] == [
        "A_003",
        "C_002",
    ]


def test_refuses_to_run_when_no_fresh_group_remains():
    inventory = _inventory({"U": (1000, 500, 2), "E": (2000, 1000, 2)})
    current = _current({"raw-1000-500": ["U"], "raw-2000-1000": ["E"]}, exposed=[])
    with pytest.raises(ValueError, match="no fresh group"):
        extend.fresh_rows(inventory, current, unresolved=[])


def test_command_line_writes_two_files_and_refuses_to_overwrite(tmp_path):
    import subprocess

    inventory, current = _setup()
    (tmp_path / "inventory.json").write_text(json.dumps(inventory))
    (tmp_path / "current.json").write_text(json.dumps(current))
    command = [
        sys.executable,
        str(ROOT / "scripts/extend_segmenter_inputs.py"),
        "--inventory",
        str(tmp_path / "inventory.json"),
        "--manifest",
        str(tmp_path / "current.json"),
        "--unresolved",
        "D",
        "--output",
        str(tmp_path / "extended.json"),
        "--fetch-output",
        str(tmp_path / "fetch.json"),
    ]
    subprocess.run(command, check=True, timeout=60)
    assert (
        json.loads((tmp_path / "extended.json").read_text())["rows"][-1]["frame"]
        == "C_002"
    )
    assert len(json.loads((tmp_path / "fetch.json").read_text())["rows"]) == 2
    again = subprocess.run(command, capture_output=True, timeout=60)
    assert again.returncode != 0
