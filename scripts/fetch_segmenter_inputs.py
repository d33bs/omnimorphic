"""Materialize the frozen Part 2 inputs with verified, bounded ZIP byte ranges."""

import argparse
import hashlib
import http.client
import json
import re
import struct
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections.abc import Generator, Iterable, Iterator
from pathlib import Path
from typing import TypedDict

CHUNK = 1 << 20
MAX_COMPRESSED_BYTES = 1_000_000_000
MAX_DIRECTORY_BYTES = 300_000
NPY_MAGIC = b"\x93NUMPY"
EOCD = struct.Struct("<4s4H2IH")
ZIP64_LOCATOR = struct.Struct("<4sIQI")
ZIP64_EOCD = struct.Struct("<4sQ2H2I4Q")
LOCAL_HEADER = struct.Struct("<4s5H3I2H")
ROLES = {"image": "images", "masks": "masks"}


class Archive(TypedDict):
    url: str
    archive_bytes: int
    etag: str
    central_directory_sha256: str


class Member(TypedDict):
    name: str
    size: int
    compressed: int
    crc32: str
    header_offset: int


class Row(TypedDict):
    frame: str
    group: str
    split: str
    source: str
    members: dict[str, Member]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _matches(pattern: str, value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def _integer(value: object, minimum: int, maximum: int) -> bool:
    return type(value) is int and minimum <= value <= maximum


def _load_manifest(raw: bytes) -> tuple[Archive, list[Row], int]:
    manifest = json.loads(raw)
    archive: Archive = manifest["archive"]
    url = urllib.parse.urlsplit(archive["url"])
    if (
        not url.hostname
        or url.username is not None
        or url.fragment
        or (
            url.scheme != "https"
            and not (url.scheme == "http" and url.hostname == "127.0.0.1")
        )
    ):
        raise ValueError(
            "Expected an HTTPS archive URL (HTTP is only for loopback fixtures)"
        )
    if not _matches(r'"[!#-~\x80-\xff]*"', archive["etag"]):
        raise ValueError("Expected a strong archive ETag")
    if not _integer(archive["archive_bytes"], EOCD.size + 1, 2**64 - 1):
        raise ValueError("Invalid archive byte length")
    if not _matches(r"[0-9a-f]{64}", archive["central_directory_sha256"]):
        raise ValueError("Invalid central directory SHA-256")
    rows: list[Row] = manifest["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of manifest rows")
    groups = {}
    frames = set()
    offsets = set()
    compressed_bytes = 0
    for row in rows:
        frame, group, split, source = (
            row["frame"],
            row["group"],
            row["split"],
            row["source"],
        )
        if not _matches(r"[A-Z][A-Z0-9]*_[0-9]+", frame) or frame in frames:
            raise ValueError(f"Invalid or duplicate frame: {frame!r}")
        frames.add(frame)
        if split not in ("train", "evaluation") or source not in ("staged", "archive"):
            raise ValueError(f"{frame}: invalid split or source")
        if split == "evaluation" and source != "archive":
            raise ValueError(f"{frame}: evaluation requires a fresh archive frame")
        if (
            not isinstance(group, str)
            or not group
            or groups.setdefault(group, split) != split
        ):
            raise ValueError(f"{frame}: invalid group or group crosses splits")
        if set(row["members"]) != set(ROLES):
            raise ValueError(f"{frame}: expected image and masks members")
        for role, folder in ROLES.items():
            member = row["members"][role]
            offset = member["header_offset"]
            if (
                member["name"] != f"{frame}/{folder}/{frame}_{role}_0001.npy"
                or not _matches(r"[0-9a-f]{8}", member["crc32"])
                or not _integer(member["size"], len(NPY_MAGIC), 2**64 - 1)
                or not _integer(member["compressed"], 1, archive["archive_bytes"] - 1)
                or not _integer(offset, 0, archive["archive_bytes"] - LOCAL_HEADER.size)
                or offset + LOCAL_HEADER.size + member["compressed"]
                >= archive["archive_bytes"]
                or offset in offsets
            ):
                raise ValueError(f"{frame}.{role}: invalid or duplicate archive member")
            offsets.add(offset)
            if source == "archive":
                compressed_bytes += member["compressed"]
    if compressed_bytes > MAX_COMPRESSED_BYTES:
        raise ValueError(
            f"Archive members exceed {MAX_COMPRESSED_BYTES} compressed bytes"
        )
    return archive, rows, compressed_bytes


def _range(archive: Archive, offset: int, count: int) -> Iterator[bytes]:
    total = archive["archive_bytes"]
    if not (0 < count < total and 0 <= offset <= total - count):
        raise ValueError("Refusing an invalid or full-archive byte range")
    end = offset + count - 1
    request = urllib.request.Request(
        archive["url"],
        headers={
            "Range": f"bytes={offset}-{end}",
            "If-Match": archive["etag"],
            "Accept-Encoding": "identity",
        },
    )
    try:
        response = urllib.request.build_opener(NoRedirect()).open(request, timeout=60)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise ValueError(
            f"Archive range bytes={offset}-{end} returned HTTP {exc.code}"
        ) from exc
    with response:
        headers = response.headers
        if (
            response.status != 206
            or headers.get_all("Content-Range") != [f"bytes {offset}-{end}/{total}"]
            or headers.get_all("ETag") != [archive["etag"]]
            or headers.get_all("Content-Length") not in (None, [str(count)])
            or headers.get_all("Content-Encoding") not in (None, ["identity"])
        ):
            raise ValueError(
                "Archive response did not confirm the exact range and strong ETag"
            )
        remaining = count
        while remaining:
            data = response.read(min(remaining, CHUNK))
            if not data:
                raise ValueError("Truncated archive byte range")
            remaining -= len(data)
            yield data
        if response.read(1):
            raise ValueError("Oversized archive byte range")


def _metadata(archive: Archive, offset: int, count: int) -> bytes:
    return b"".join(_range(archive, offset, count))


def _directory_start(archive: Archive) -> int:
    total = archive["archive_bytes"]
    end_offset = total - EOCD.size
    end = _metadata(archive, end_offset, EOCD.size)
    if not end.startswith(b"PK\x05\x06") or end[-2:] != b"\x00\x00":
        # A ZIP comment can move the end record, but it is at most 65,535 bytes.
        tail_offset = max(1, total - EOCD.size - 65_535)
        tail = _metadata(archive, tail_offset, total - tail_offset)
        index = len(tail)
        while (index := tail.rfind(b"PK\x05\x06", 0, index)) >= 0:
            if len(tail) - index < EOCD.size:
                continue
            comment_length = EOCD.unpack_from(tail, index)[-1]
            if index + EOCD.size + comment_length == len(tail):
                end_offset = tail_offset + index
                end = tail[index : index + EOCD.size]
                break
        else:
            raise ValueError("ZIP end record not found")
    _, disk, cd_disk, disk_entries, entries, size, offset, _ = EOCD.unpack(end)
    directory_end = end_offset
    if size == 0xFFFFFFFF or offset == 0xFFFFFFFF or entries == 0xFFFF:
        locator_offset = end_offset - ZIP64_LOCATOR.size
        signature, locator_disk, record_offset, disks = ZIP64_LOCATOR.unpack(
            _metadata(archive, locator_offset, ZIP64_LOCATOR.size)
        )
        if (signature, locator_disk, disks) != (b"PK\x06\x07", 0, 1):
            raise ValueError("Invalid single-disk ZIP64 locator")
        (
            signature,
            record_size,
            _,
            _,
            disk,
            cd_disk,
            disk_entries,
            entries,
            size,
            offset,
        ) = ZIP64_EOCD.unpack(_metadata(archive, record_offset, ZIP64_EOCD.size))
        if (
            signature != b"PK\x06\x06"
            or record_size < 44
            or record_offset + record_size + 12 != locator_offset
        ):
            raise ValueError("Invalid ZIP64 end record")
        directory_end = record_offset
    if (
        disk
        or cd_disk
        or disk_entries != entries
        or not (0 < size <= MAX_DIRECTORY_BYTES and offset + size <= directory_end)
    ):
        raise ValueError("Invalid or oversized ZIP central directory")
    directory = _metadata(archive, offset, size)
    if hashlib.sha256(directory).hexdigest() != archive["central_directory_sha256"]:
        raise ValueError("ZIP central directory SHA-256 mismatch")
    return offset


def _archive_chunks(
    archive: Archive, member: Member, directory_start: int
) -> Generator[bytes, None, None]:
    offset = member["header_offset"]
    name = member["name"].encode("ascii")
    size, compressed = member["size"], member["compressed"]
    if offset + LOCAL_HEADER.size + len(name) + compressed > directory_start:
        raise ValueError("ZIP member extends past the file data")
    fixed = _metadata(archive, offset, LOCAL_HEADER.size)
    signature, _, flags, method, _, _, crc, packed, raw, name_len, extra_len = (
        LOCAL_HEADER.unpack(fixed)
    )
    # Support DEFLATE option bits, a data descriptor, and the UTF-8 flag.
    if signature != b"PK\x03\x04" or flags & ~0x080E or method not in (0, 8):
        raise ValueError("Invalid or unsupported ZIP local header")
    name_start = offset + LOCAL_HEADER.size
    data_start = name_start + name_len + extra_len
    if name_len != len(name) or data_start + compressed > directory_start:
        raise ValueError("Invalid ZIP member name length or data range")
    if _metadata(archive, name_start, name_len) != name:
        raise ValueError("ZIP local member name mismatch")
    if not flags & 8 and (
        crc != int(member["crc32"], 16)
        or packed not in (compressed, 0xFFFFFFFF)
        or raw not in (size, 0xFFFFFFFF)
    ):
        raise ValueError("ZIP local member CRC or size mismatch")
    chunks = _range(archive, data_start, compressed)
    if method == 0:
        yield from chunks
        return
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    for data in chunks:
        while data:
            output = decoder.decompress(data, CHUNK)
            if decoder.unused_data:
                raise ValueError("Trailing data in ZIP DEFLATE member")
            if output:
                yield output
            data = decoder.unconsumed_tail
    if not decoder.eof:
        raise ValueError("Incomplete ZIP DEFLATE member")


def _write_verified(
    path: Path, chunks: Iterable[bytes], member: Member
) -> dict[str, str | int]:
    size = crc = 0
    magic = b""
    digest = hashlib.sha256()
    with path.open("xb") as stream:
        for data in chunks:
            size += len(data)
            if size > member["size"]:
                raise ValueError("Member exceeds its declared uncompressed size")
            if len(magic) < len(NPY_MAGIC):
                magic = (magic + data[: len(NPY_MAGIC)])[: len(NPY_MAGIC)]
                if not NPY_MAGIC.startswith(magic):
                    raise ValueError("Member does not have NPY magic bytes")
            crc = zlib.crc32(data, crc)
            digest.update(data)
            stream.write(data)
    if size != member["size"] or f"{crc:08x}" != member["crc32"]:
        raise ValueError("Member size or CRC32 mismatch")
    return {"size": size, "crc32": f"{crc:08x}", "sha256": digest.hexdigest()}


def _staged_chunks(path: Path, size: int) -> Generator[bytes, None, None]:
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Staged file missing or wrong size: {path}")
    with path.open("rb") as stream:
        yield from iter(lambda: stream.read(CHUNK), b"")


def fetch(manifest: Path, output: Path, staged: Path, receipt: Path) -> None:
    raw = manifest.read_bytes()
    archive, rows, compressed_bytes = _load_manifest(raw)
    targets = [output / f"{row['frame']}.{role}.npy" for row in rows for role in ROLES]
    for target in [*targets, receipt]:
        if target.exists() or target.is_symlink():
            raise ValueError(f"Refusing to overwrite: {target}")
    resolved_receipt = receipt.resolve()
    if resolved_receipt == output.resolve() or any(
        resolved_receipt.is_relative_to(target.resolve()) for target in targets
    ):
        raise ValueError("Receipt path conflicts with an output path")
    output.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    members = []
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        work = Path(temporary)
        for source in ("staged", "archive"):
            if source == "archive" and not compressed_bytes:
                break
            # Do not access the archive until all staged files pass verification.
            directory_start = _directory_start(archive) if source == "archive" else None
            for row in rows:
                if row["source"] != source:
                    continue
                for role in ROLES:
                    member = row["members"][role]
                    name = f"{row['frame']}.{role}.npy"
                    path = work / name
                    if directory_start is None:
                        chunks = _staged_chunks(staged / name, member["size"])
                    else:
                        chunks = _archive_chunks(archive, member, directory_start)
                    try:
                        actual = _write_verified(path, chunks, member)
                    except (
                        OSError,
                        ValueError,
                        http.client.HTTPException,
                        zlib.error,
                    ) as exc:
                        raise ValueError(f"{name}: {exc}") from exc
                    finally:
                        chunks.close()
                    if source == "staged":
                        path.chmod(0o444)
                    members.append(
                        {
                            "frame": row["frame"],
                            "group": row["group"],
                            "split": row["split"],
                            "source": source,
                            "role": role,
                            "name": member["name"],
                            "path": name,
                            **actual,
                        }
                    )
        with tempfile.TemporaryDirectory(dir=receipt.parent) as receipt_dir:
            pending_receipt = Path(receipt_dir) / "receipt.json"
            with pending_receipt.open("x", encoding="utf-8") as stream:
                json.dump(
                    {
                        "archive": archive,
                        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                        "archive_compressed_bytes": compressed_bytes,
                        "members": members,
                    },
                    stream,
                    indent=2,
                )
                stream.write("\n")
            for target in targets:
                (work / target.name).replace(target)
            pending_receipt.replace(receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("manifest", "output", "staged", "receipt"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    try:
        fetch(args.manifest, args.output, args.staged, args.receipt)
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
        parser.exit(1, f"Fetch failed: {exc}\n")


if __name__ == "__main__":
    main()
