"""Extend the frozen Part 2 manifest with fresh test frames from unused groups.

The original manifest stays untouched. The extended manifest keeps its rows
first and in order, then appends one frame from every group that is still
unused. A group is one uncompressed image-and-mask size pair, as in the
original selection. A group is fresh when the current manifest does not use it
and none of its series was opened for engineering or has an unresolved link to
another series. The frame is the median frame of the group's largest series
(ties go to the alphabetically first series), so the choice uses no labels.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROLES = {"image": "images", "masks": "masks"}


def _frame_number(frame: str) -> int:
    return int(frame.rsplit("_", 1)[1])


def _groups(inventory: dict) -> dict[str, dict[str, list[str]]]:
    """Map group id -> series -> frames, from the train archive index."""
    train = inventory["train"]
    entries = train["entries"]
    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for series, frames in train["groups"].items():
        for frame in frames:
            image = entries[f"{frame}/images/{frame}_image_0001.npy"]
            masks = entries[f"{frame}/masks/{frame}_masks_0001.npy"]
            groups[f"raw-{image['size']}-{masks['size']}"][series].append(frame)
    return groups


def _row(inventory: dict, frame: str, group: str) -> dict:
    entries = inventory["train"]["entries"]
    members = {}
    for role, folder in ROLES.items():
        name = f"{frame}/{folder}/{frame}_{role}_0001.npy"
        entry = entries[name]
        members[role] = {
            "name": name,
            "size": entry["size"],
            "compressed": entry["compressed"],
            "crc32": entry["crc32"],
            "header_offset": entry["header_offset"],
        }
    return {
        "frame": frame,
        "group": group,
        "split": "evaluation",
        "source": "archive",
        "members": members,
    }


def fresh_rows(inventory: dict, current: dict, unresolved: list[str]) -> list[dict]:
    """Choose one evaluation row for each group the current manifest leaves unused."""
    basis = current["selection_basis"]
    used = set(basis["group_series"])
    used |= {row["group"] for row in current["rows"]}
    blocked = set(basis["exposed_series_excluded_from_evaluation"]) | set(unresolved)
    rows = []
    for group, series in sorted(_groups(inventory).items()):
        if group in used or set(series) & blocked:
            continue
        largest = sorted(series, key=lambda name: (-len(series[name]), name))[0]
        frames = sorted(series[largest], key=_frame_number)
        rows.append(_row(inventory, frames[len(frames) // 2], group))
    if not rows:
        raise ValueError("no fresh group is left to add")
    return sorted(rows, key=lambda row: row["frame"])


def extend(inventory: dict, current: dict, unresolved: list[str]) -> tuple[dict, dict]:
    """Return the extended manifest and a fetch manifest with only the new rows."""
    added = fresh_rows(inventory, current, unresolved)
    basis = dict(current["selection_basis"])
    basis["extension"] = {
        "status": "provisional engineering pilot",
        "rule": (
            "One frame from every group the earlier manifest left unused: the median "
            "frame of the group's largest series, with ties to the alphabetically "
            "first series. The rule uses archive index metadata only; no labels were "
            "inspected. Groups holding an exposed or unresolved series are skipped."
        ),
        "unresolved_series_excluded": sorted(unresolved),
        "added_frames": [row["frame"] for row in added],
        "added_groups": [row["group"] for row in added],
        "note": (
            "The validation frame and the first training frames are unchanged, so "
            "the gate settings and renderer fit match the earlier benchmark."
        ),
    }
    extended = {
        "archive": current["archive"],
        "selection_basis": basis,
        "rows": [*current["rows"], *added],
    }
    fetch = {"archive": current["archive"], "rows": added}
    return extended, fetch


def _write_new(path: Path, document: dict) -> None:
    with path.open("x") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--unresolved", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fetch-output", type=Path, required=True)
    args = parser.parse_args()
    extended, fetch = extend(
        json.loads(args.inventory.read_text()),
        json.loads(args.manifest.read_text()),
        args.unresolved,
    )
    _write_new(args.output, extended)
    _write_new(args.fetch_output, fetch)


if __name__ == "__main__":
    main()
