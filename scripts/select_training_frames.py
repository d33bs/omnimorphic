"""Choose extra labeled training frames from groups that are not held out.

The earlier manifest fixes the validation and test groups and the frames already
used. This script adds training frames only from the other groups. A group is one
uncompressed image-and-mask size pair, as in the earlier selection. From each
series it takes ``per-series`` frames spread evenly across the series' time
order, so the choice uses archive index metadata only and no labels. The new
rows are packed into fetch manifests that each stay under the byte cap that the
fetch step enforces.

Optional validation groups are set aside from training. Each gets one evaluation
frame (the median frame of its largest series) for choosing training settings.
Three manifests come out: a combined one, a selection manifest that lists the
training frames and the validation frames but none of the test frames, and a
final manifest with the original evaluation rows and no extra validation rows.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extend_segmenter_inputs import _frame_number, _groups, _row

DEFAULT_BATCH_BYTES = 950_000_000  # the fetch step refuses more than 1,000,000,000


def _spread(frames: list[str], count: int) -> list[str]:
    """Pick ``count`` frames from the middle of equal slices of the time order."""
    if len(frames) <= count:
        return frames
    return [frames[(2 * i + 1) * len(frames) // (2 * count)] for i in range(count)]


def _compressed(row: dict) -> int:
    return sum(member["compressed"] for member in row["members"].values())


def _pack(rows: list[dict], batch_bytes: int) -> list[list[dict]]:
    batches: list[list[dict]] = [[]]
    total = 0
    for row in rows:
        size = _compressed(row)
        if size > batch_bytes:
            raise ValueError(
                f"{row['frame']} is larger than the batch cap ({size} > {batch_bytes})"
            )
        if total + size > batch_bytes:
            batches.append([])
            total = 0
        batches[-1].append(row)
        total += size
    return batches


def validation_rows(inventory: dict, manifest: dict, groups: list[str]) -> list[dict]:
    """One evaluation row per validation group: the median frame of its largest series."""
    held_out = {r["group"] for r in manifest["rows"] if r["split"] == "evaluation"}
    known = _groups(inventory)
    rows = []
    for group in groups:
        if group not in known:
            raise ValueError(f"{group} is not in the archive index")
        if group in held_out:
            raise ValueError(f"{group} is already held out")
        series = known[group]
        largest = sorted(series, key=lambda name: (-len(series[name]), name))[0]
        frames = sorted(series[largest], key=_frame_number)
        rows.append(_row(inventory, frames[len(frames) // 2], group))
    return rows


def train_rows(
    inventory: dict,
    manifest: dict,
    per_series: int = 2,
    excluded_groups: tuple[str, ...] | list[str] = (),
) -> list[dict]:
    """New training rows from groups that are neither held out nor excluded."""
    train = inventory["train"]
    entries = train["entries"]
    held_out = {r["group"] for r in manifest["rows"] if r["split"] == "evaluation"}
    held_out |= set(excluded_groups)
    used = {r["frame"] for r in manifest["rows"]}
    chosen = []
    for series in sorted(train["groups"]):
        by_group = defaultdict(list)
        for frame in sorted(train["groups"][series], key=_frame_number):
            image = entries[f"{frame}/images/{frame}_image_0001.npy"]
            masks = entries[f"{frame}/masks/{frame}_masks_0001.npy"]
            group = f"raw-{image['size']}-{masks['size']}"
            if group not in held_out and frame not in used:
                by_group[group].append(frame)
        for group, frames in by_group.items():
            for frame in _spread(frames, per_series):
                chosen.append({**_row(inventory, frame, group), "split": "train"})
    if not chosen:
        raise ValueError("no trainable frame is left to add")
    return chosen


def select_training(
    inventory: dict,
    manifest: dict,
    per_series: int = 2,
    batch_bytes: int = DEFAULT_BATCH_BYTES,
    validation_groups: tuple[str, ...] | list[str] = (),
) -> list[list[dict]]:
    """Return batches of new training rows, each batch under ``batch_bytes``."""
    rows = train_rows(inventory, manifest, per_series, validation_groups)
    return _pack(rows, batch_bytes)


def build(
    inventory: dict,
    manifest: dict,
    per_series: int = 2,
    batch_bytes: int = DEFAULT_BATCH_BYTES,
    validation_groups: tuple[str, ...] | list[str] = (),
) -> dict:
    """Return the combined, selection and final manifests and the fetch manifests."""
    validation = validation_rows(inventory, manifest, list(validation_groups))
    added = train_rows(inventory, manifest, per_series, validation_groups)
    batches = _pack([*validation, *added], batch_bytes)
    archive = manifest["archive"]
    basis = dict(manifest.get("selection_basis", {}))
    basis["training_extension"] = {
        "status": "provisional engineering pilot",
        "rule": (
            "Extra training frames only from groups that are not validation or test "
            f"groups: {per_series} frames per series, spread evenly across the "
            "series' time order. Archive index metadata only; no labels inspected."
        ),
        "added_frames": [row["frame"] for row in added],
        "validation_groups": list(validation_groups),
        "validation_frames": [row["frame"] for row in validation],
        "groups_are_inferred_not_verified_embryos": True,
    }
    rows = manifest["rows"]
    evaluation = [row for row in rows if row["split"] == "evaluation"]
    train = [row for row in rows if row["split"] == "train"]
    selection_basis = {
        **basis,
        "note": (
            "Selection manifest: training frames, the first evaluation frame, and "
            "the extra validation frames. No test frame is listed."
        ),
    }
    return {
        "combined": {
            "archive": archive,
            "selection_basis": basis,
            "rows": [*rows, *validation, *added],
        },
        "selection": {
            "archive": archive,
            "selection_basis": selection_basis,
            "rows": [*train, *added, evaluation[0], *validation],
        },
        "final": {
            "archive": archive,
            "selection_basis": basis,
            "rows": [*rows, *added],
        },
        "fetches": [{"archive": archive, "rows": batch} for batch in batches],
    }


def _write_new(path: Path, document: dict) -> None:
    with path.open("x") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--per-series", type=int, default=2)
    parser.add_argument("--batch-bytes", type=int, default=DEFAULT_BATCH_BYTES)
    parser.add_argument("--validation-group", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-output", type=Path)
    parser.add_argument("--final-output", type=Path)
    parser.add_argument("--fetch-prefix", type=Path, required=True)
    args = parser.parse_args()
    built = build(
        json.loads(args.inventory.read_text()),
        json.loads(args.manifest.read_text()),
        args.per_series,
        args.batch_bytes,
        args.validation_group,
    )
    _write_new(args.output, built["combined"])
    if args.selection_output:
        _write_new(args.selection_output, built["selection"])
    if args.final_output:
        _write_new(args.final_output, built["final"])
    for number, fetch in enumerate(built["fetches"], start=1):
        _write_new(Path(f"{args.fetch_prefix}-{number}.json"), fetch)
    rows = [row for fetch in built["fetches"] for row in fetch["rows"]]
    total = sum(_compressed(row) for row in rows)
    print(
        f"{len(rows)} frames in {len(built['fetches'])} fetches, "
        f"{total / 1e9:.2f} GB compressed, {len({r['group'] for r in rows})} groups"
    )


if __name__ == "__main__":
    main()
