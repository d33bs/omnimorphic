"""Bounded, engineering-only BlastoSPIM Figshare pilot."""

import argparse
import gzip
import hashlib
import io
import json
import re
import shutil
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

ARTICLE = "https://api.figshare.com/v2/articles/26540593"
ALLOWED = frozenset({"M3_005", "F24_008", "H9_002", "H10_015", "M14_013"})
NAME = re.compile(r"^([A-Za-z][A-Za-z0-9]*_[0-9]+)_(image|masks)_0001\.npy\.gz$")


def _read_url(url, limit=2_000_000):
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read(limit + 1)


def plan(metadata, names, max_bytes):
    """Pin complete image and mask pairs under a compressed byte limit."""
    if metadata.get("id") != 26540593 or "CC0" not in str(metadata.get("license", {})):
        raise ValueError("Expected Figshare article 26540593 with CC0 license")
    if not 3 <= len(names) <= 5 or len(set(names)) != len(names):
        raise ValueError("Select 3 to 5 distinct specimen groups")
    if any(group not in ALLOWED for group in names):
        raise ValueError("Select distinct allowed non-Blast groups")
    if max_bytes <= 0:
        raise ValueError("Byte budget must be positive")
    found = {}
    for file in metadata.get("files", []):
        match = NAME.fullmatch(file.get("name", ""))
        if not match or match[1] not in names:
            continue
        url = file.get("downloadUrl") or file.get("download_url")
        size, digest, file_id = (
            file.get("size"),
            file.get("computed_md5"),
            file.get("id"),
        )
        if (
            not isinstance(file_id, int)
            or not isinstance(size, int)
            or size <= 0
            or not isinstance(digest, str)
            or not re.fullmatch(r"[a-fA-F0-9]{32}", digest)
            or not isinstance(url, str)
            or urlparse(url).scheme != "https"
            or urlparse(url).hostname != "ndownloader.figshare.com"
        ):
            raise ValueError("Incomplete or unsafe Figshare file metadata")
        key = (match[1], match[2])
        if key in found:
            raise ValueError("Duplicate pilot file")
        found[key] = {
            "id": file_id,
            "name": file["name"],
            "size": size,
            "computed_md5": digest.lower(),
            "download_url": url,
        }
    pairs = []
    for name in names:
        try:
            pairs.append((found[(name, "image")], found[(name, "masks")]))
        except KeyError as error:
            raise ValueError(f"Missing image or mask for {name}") from error
    if sum(file["size"] for pair in pairs for file in pair) > max_bytes:
        raise ValueError("Compressed files exceed byte budget")
    return pairs


def _array(payload, is_mask):
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
            array = np.load(stream, allow_pickle=False)
    except (OSError, ValueError, EOFError) as error:
        raise ValueError("Invalid gzipped NPY file") from error
    if array.ndim != 3 or any(length == 0 for length in array.shape):
        raise ValueError("Expected nonempty 3D NPY array")
    if is_mask:
        if array.dtype.kind not in "iu" or np.any(array < 0) or not np.any(array > 0):
            raise ValueError("Masks must contain nonempty unsigned instance labels")
    elif array.dtype.kind not in "uif" or not np.all(np.isfinite(array)):
        raise ValueError("Image must contain finite numeric voxels")
    return array


def download(pairs, output, fetch=_read_url, axes=None, spacing=None):
    """Validate all files before publishing a fresh output directory."""
    output = Path(output)
    if output.exists():
        raise ValueError("Output directory already exists")
    if axes is not None and sorted(axes) != sorted("ZYX"):
        raise ValueError("Axes must be a permutation of ZYX")
    if spacing is not None and (
        axes is None or len(spacing) != 3 or any(x <= 0 for x in spacing)
    ):
        raise ValueError("Spacing needs audited axes and three positive values")
    staged = []
    for image_file, mask_file in pairs:
        arrays = []
        for file, is_mask in ((image_file, False), (mask_file, True)):
            url = file["download_url"]
            payload = _read_url(url, file["size"]) if fetch is _read_url else fetch(url)
            if len(payload) != file["size"]:
                raise ValueError("Downloaded size differs from ledger")
            if hashlib.md5(payload).hexdigest() != file["computed_md5"]:
                raise ValueError("Downloaded MD5 differs from ledger")
            arrays.append(_array(payload, is_mask))
            staged.append((file, payload))
        if arrays[0].shape != arrays[1].shape:
            raise ValueError("Image and mask shapes differ")
    output.mkdir(parents=True)
    try:
        for file, payload in staged:
            (output / file["name"]).write_bytes(payload)
        rows = []
        for image, mask in pairs:
            rows.append(
                {
                    "image_id": image["name"].removesuffix("_image_0001.npy.gz"),
                    "specimen_id": image["name"].split("_")[0]
                    + "_"
                    + image["name"].split("_")[1],
                    "split": "engineering",
                    "image": image["name"],
                    "labels": mask["name"],
                    "axes": axes,
                    "voxel_size_um": spacing,
                }
            )
        (output / "ledger.json").write_text(
            json.dumps(
                {"article": ARTICLE, "files": [f for pair in pairs for f in pair]},
                indent=2,
            )
            + "\n"
        )
        (output / "manifest.json").write_text(
            json.dumps(
                {"scientific": False, "purpose": "engineering only", "rows": rows},
                indent=2,
            )
            + "\n"
        )
    except Exception:
        shutil.rmtree(output)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", help="3 to 5 explicit specimen names")
    parser.add_argument("--max-bytes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--axes", choices=("ZYX", "ZXY", "YZX", "YXZ", "XZY", "XYZ"))
    parser.add_argument("--spacing-um", nargs=3, type=float)
    args = parser.parse_args()
    metadata = json.loads(_read_url(ARTICLE))
    pairs = plan(metadata, args.names, args.max_bytes)
    print(
        json.dumps(
            {
                "files": [f for pair in pairs for f in pair],
                "total_bytes": sum(f["size"] for p in pairs for f in p),
            },
            indent=2,
        )
    )
    if args.download:
        download(pairs, args.output, axes=args.axes, spacing=args.spacing_um)


if __name__ == "__main__":
    main()
