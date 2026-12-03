"""Read only the indexed metadata of the four publisher BlastoSPIM 1.0 ZIPs."""

import argparse
import hashlib
import json
import re
import struct
import tempfile
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

BASE = "https://blastospim.flatironinstitute.org/sample/BlastoSPIM1_"
ARCHIVES = ("train", "val", "test_lowSNR", "test_modSNR")
TAIL = 65_536
MAX_DIRECTORY = 300_000


def _range(url, start, end, total, etag):
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "If-Match": etag}
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        expected = f"bytes {start}-{end}/{total}"
        if (
            response.status != 206
            or response.headers.get("Content-Range") != expected
            or response.headers.get("ETag") != etag
        ):
            raise ValueError(
                "Range or archive identity was not confirmed; refusing full download"
            )
        payload = response.read(end - start + 2)
    if len(payload) != end - start + 1:
        raise ValueError("Truncated or oversized byte-range response")
    return payload


def inventory(split):
    url = f"{BASE}{split}.zip"
    with urllib.request.urlopen(
        urllib.request.Request(url, method="HEAD"), timeout=20
    ) as response:
        total = int(response.headers["Content-Length"])
        etag = response.headers.get("ETag")
    if not etag or etag.startswith("W/") or total < TAIL:
        raise ValueError(
            "Expected a strong archive identity and a ZIP larger than its tail"
        )
    tail_start = total - TAIL
    tail = _range(url, tail_start, total - 1, total, etag)
    index = tail.rfind(b"PK\x05\x06")
    if index < 20 or tail[index - 20 : index - 16] != b"PK\x06\x07":
        raise ValueError("Expected a ZIP64 directory locator")
    locator = struct.unpack_from("<4sLQL", tail, index - 20)[2] - tail_start
    if locator < 0 or locator + 56 > len(tail):
        raise ValueError("ZIP64 record outside the allowed range")
    header = struct.unpack_from("<4sQ2H2L4Q", tail, locator)
    size, offset = header[-2:]
    if header[0] != b"PK\x06\x06" or not (
        0 < size <= MAX_DIRECTORY and 0 <= offset <= total - size
    ):
        raise ValueError("Invalid or oversized ZIP64 directory")
    directory = _range(url, offset, offset + size - 1, total, etag)
    # The sparse file contains metadata only. Member decompression is not performed.
    with tempfile.TemporaryFile() as file:
        file.seek(offset)
        file.write(directory)
        file.seek(max(offset + size, tail_start))
        file.write(tail[max(0, offset + size - tail_start) :])
        with zipfile.ZipFile(file) as archive:
            entries = {
                entry.filename: {
                    "size": entry.file_size,
                    "compressed": entry.compress_size,
                    "crc32": f"{entry.CRC:08x}",
                    "header_offset": entry.header_offset,
                }
                for entry in archive.infolist()
                if entry.filename.endswith(".npy")
            }
    groups = defaultdict(list)
    for path in entries:
        match = re.fullmatch(r"([^/]+)/images/\1_image_0001\.npy", path)
        if match:
            frame = match[1]
            groups[frame.rsplit("_", 1)[0]].append(frame)
    return {
        "url": url,
        "archive_bytes": total,
        "etag": etag,
        "central_directory_sha256": hashlib.sha256(directory).hexdigest(),
        "groups": dict(groups),
        "entries": entries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output path already exists")
    data = {name: inventory(name) for name in ARCHIVES}
    with args.output.open("x") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
