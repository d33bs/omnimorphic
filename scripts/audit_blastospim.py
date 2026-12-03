"""Build a provisional series-disjoint allocation from locally audited publisher inventories."""

import argparse
import gzip
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

SOURCES = {
    "dataset_doi": "10.25452/figshare.plus.26540593.v1",
    "paper_doi": "10.1242/dev.202817",
    "license": "CC0",
    "spacing_zyx_um": [2.0, 0.208, 0.208],
}
DEVELOPMENT = {"M3", "H9", "H10"}


def allocate(inventory, series):
    memberships = {}
    frames = {}
    for label, archive in inventory.items():
        for embryo, images in archive["groups"].items():
            if embryo not in series:
                raise ValueError(f"Unknown publisher series: {embryo}")
            memberships.setdefault(embryo, set()).add(label)
            for image in images:
                if image in frames:
                    raise ValueError(f"Duplicate published frame: {image}")
                frames[image] = embryo, label
    eligible = sorted(
        memberships.keys() - DEVELOPMENT,
        key=lambda x: hashlib.sha256(
            f"omnimorphic-blastospim-v1:{x}".encode()
        ).digest(),
    )
    n = len(eligible)
    if n < 12 or not memberships.keys() >= DEVELOPMENT:
        raise ValueError(
            "Expected the full BlastoSPIM 1.0 inventory and development series"
        )
    groups = dict.fromkeys(eligible[: n // 5], "test")
    groups.update(dict.fromkeys(eligible[n // 5 : 2 * n // 5], "validation"))
    groups.update(dict.fromkeys([*eligible[2 * n // 5 :], *DEVELOPMENT], "train"))
    rows = [
        {
            "image_id": frame,
            "publisher_series_id": embryo,
            "published_archive": upstream,
            "split": groups[embryo],
        }
        for frame, (embryo, upstream) in sorted(frames.items())
    ]
    return groups, memberships, rows


def audit_pair(folder, inventory, image_id):
    shapes = {}
    archive = inventory["train"]
    for kind, subfolder in [("image", "images"), ("masks", "masks")]:
        name = f"{image_id}_{kind}_0001.npy"
        path = folder / f"{name}.gz"
        record = archive["entries"][f"{image_id}/{subfolder}/{name}"]
        crc = 0
        size = 0
        raw_hash = hashlib.sha256()
        with gzip.open(path, "rb") as f:
            for piece in iter(lambda: f.read(1 << 20), b""):
                size += len(piece)
                if size > record["size"]:
                    raise ValueError("Decompressed file exceeded publisher entry size")
                crc = zlib.crc32(piece, crc)
                raw_hash.update(piece)
        if size != record["size"] or f"{crc:08x}" != record["crc32"]:
            raise ValueError(f"Archive member mismatch: {name}")
        with gzip.open(path, "rb") as f:
            arr = np.load(f, allow_pickle=False)
        shapes[kind] = list(arr.shape)
        record = {
            **record,
            "name": path.name,
            "npy_sha256": raw_hash.hexdigest(),
            "dtype": str(arr.dtype),
        }
        shapes[f"{kind}_entry"] = record
        if kind == "masks":
            shapes["annotated_instances"] = int(np.unique(arr[arr > 0]).size)
        del arr
    if shapes["image"] != shapes["masks"]:
        raise ValueError("Image/mask geometry mismatch")
    return shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inv = json.loads(args.inventory.read_text())
    site = json.loads(args.series.read_text())
    groups, memberships, rows = allocate(inv, site["series"])
    inspected = {
        name: audit_pair(args.pairs, inv, name)
        for name in ("M3_005", "H10_015", "H9_002")
    }
    data = {
        "kind": "provisional_series_allocation",
        "scientific_manifest_ready": False,
        "sources": SOURCES,
        "axes": "ZYX",
        "axis_evidence": "Publisher reports XY/Z spacings; viewer maps shape[0] to depth. ZIP entry CRC/size matches local native NPY data.",
        "annotation_note": "Paper/dataset describe full nuclear labels for annotated images; evaluate other frames only after annotation and alignment audit.",
        "provisional_group": "publisher series ID, not verified biological embryo identity",
        "scientific_blocker": "The paper reports 31 distinct embryos (BlastoSPIM 1.0); archive inventory identifies 55 series. Verified additionally: no frame appears in two archives, but every validation/test series family also appears in train, and frame indices interleave across splits at adjacent time indices (e.g. F19 val 66-67 between train 65, 68-75). The paper's methods state the split is image-level, stratified by developmental stage and foreground-background intensity (DOI: 10.1242/dev.202817, PMC11574361), and defer the exact breakdown to the website. Embryo-level disjointness is therefore not established; resolve the series-to-embryo mapping (data owners: eposfai@princeton.edu, lbrown@flatironinstitute.org, hnunley@flatironinstitute.org) or accept an explicitly image-level-only split before any held-out claim.",
        "prior_engineering_embryos_train_only": sorted(DEVELOPMENT),
        "series_allocation": dict(sorted(groups.items())),
        "published_archive_overlap_with_train": {
            split: len(set(inv[split]["groups"]) & set(inv["train"]["groups"]))
            for split in inv
            if split != "train"
        },
        "published_frames": rows,
        "verified_development_pairs": inspected,
        "input_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (args.inventory, args.series)
        },
        "series_in_multiple_archives": sorted(
            k for k, v in memberships.items() if len(v) > 1
        ),
    }
    with args.output.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
