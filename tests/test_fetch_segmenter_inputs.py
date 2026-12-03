"""Exercise the standalone fetch CLI against local files and a loopback ZIP server."""

import hashlib
import io
import json
import struct
import subprocess
import sys
import threading
import zipfile
import zlib
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/fetch_segmenter_inputs.py"
ETAG = '"pilot-fixture"'


class ServerState(TypedDict):
    body: bytes
    requests: list[tuple[int, int]]
    mode: str


def npy(value):
    output = io.BytesIO()
    np.save(output, np.full((256, 256, 9), value, dtype="uint16"))
    return output.getvalue()


@pytest.fixture
def pilot(tmp_path):
    rows = []
    payloads = {}
    staged = tmp_path / "staged"
    staged.mkdir()
    archive_file = io.BytesIO()
    with zipfile.ZipFile(archive_file, "w") as archive:
        archive.writestr("unselected.bin", b"unused" * 30_000)
        for frame, split, source in (
            ("F1_095", "train", "staged"),
            ("F30_006", "evaluation", "archive"),
        ):
            members = {}
            for index, (role, directory, method) in enumerate(
                (
                    ("image", "images", zipfile.ZIP_DEFLATED),
                    ("masks", "masks", zipfile.ZIP_STORED),
                )
            ):
                filename = f"{frame}.{role}.npy"
                data = payloads[filename] = npy(index + len(rows))
                name = f"{frame}/{directory}/{frame}_{role}_0001.npy"
                entry = zipfile.ZipInfo(name)
                entry.compress_type = method
                with archive.open(entry, "w", force_zip64=True) as member:
                    member.write(data)
                info = archive.getinfo(name)
                members[role] = {
                    "name": name,
                    "size": info.file_size,
                    "compressed": info.compress_size,
                    "crc32": f"{info.CRC:08x}",
                    "header_offset": info.header_offset,
                }
                if source == "staged":
                    (staged / filename).write_bytes(data)
            rows.append(
                {
                    "frame": frame,
                    "group": frame.split("_")[0],
                    "split": split,
                    "source": source,
                    "members": members,
                }
            )
    state: ServerState = {"body": archive_file.getvalue(), "requests": [], "mode": ""}
    size, offset = struct.unpack_from("<II", state["body"], len(state["body"]) - 10)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.headers["If-Match"] == ETAG
            assert self.headers["Accept-Encoding"] == "identity"
            start, end = map(
                int, self.headers["Range"].removeprefix("bytes=").split("-")
            )
            state["requests"].append((start, end))
            data = state["body"][start : end + 1]
            mode = state["mode"]
            self.send_response({"full": 200, "redirect": 302}.get(mode, 206))
            if mode == "redirect":
                self.send_header("Location", "/redirected.zip")
            self.send_header("ETag", f"W/{ETAG}" if mode == "etag" else ETAG)
            total = len(state["body"]) + (mode == "range")
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(len(data) + (mode == "length")))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(data[:-1] if mode == "truncated" else data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        manifest = {
            "archive": {
                "url": f"http://127.0.0.1:{server.server_port}/train.zip",
                "archive_bytes": len(state["body"]),
                "etag": ETAG,
                "central_directory_sha256": hashlib.sha256(
                    state["body"][offset : offset + size]
                ).hexdigest(),
            },
            "rows": rows,
        }
        try:
            yield manifest, payloads, state
        finally:
            server.shutdown()
            thread.join()


def run_fetch(tmp_path, manifest, receipt=None):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--manifest",
            str(path),
            "--output",
            str(tmp_path / "output"),
            "--staged",
            str(tmp_path / "staged"),
            "--receipt",
            str(receipt if receipt is not None else tmp_path / "fetch.json"),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_fetches_only_selected_ranges_and_records_actual_hashes(tmp_path, pilot):
    manifest, payloads, state = pilot
    result = run_fetch(tmp_path, manifest)
    assert result.returncode == 0, result.stderr
    output = tmp_path / "output"
    assert {path.name: path.read_bytes() for path in output.iterdir()} == payloads
    receipt = json.loads((tmp_path / "fetch.json").read_text())
    assert receipt["archive"] == manifest["archive"]
    assert (
        receipt["manifest_sha256"]
        == hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()
    )
    assert {m["path"]: m["sha256"] for m in receipt["members"]} == {
        path: hashlib.sha256(data).hexdigest() for path, data in payloads.items()
    }
    for member in receipt["members"]:
        raw = payloads[member["path"]]
        assert member["crc32"] == f"{zlib.crc32(raw):08x}"
        assert member["size"] == len(raw)
    for path in (tmp_path / "staged").iterdir():
        assert path.read_bytes() == payloads[path.name]
        assert (output / path.name).stat().st_mode & 0o222 == 0
    first_fresh = manifest["rows"][1]["members"]["image"]["header_offset"]
    assert state["requests"]
    assert all(first_fresh <= start <= end for start, end in state["requests"])
    archive_members = manifest["rows"][1]["members"].values()
    expected_compressed = sum(m["compressed"] for m in archive_members)
    assert receipt["archive_compressed_bytes"] == expected_compressed
    # The only requests over 1 KiB are the exact selected payloads.
    assert (
        sum(end - start + 1 for start, end in state["requests"] if end - start >= 1024)
        == expected_compressed
    )


def test_reads_a_zip64_directory_with_an_archive_comment(tmp_path, pilot):
    manifest, _, state = pilot
    body = state["body"]
    end_offset = len(body) - 22
    _, _, _, _, entries, size, offset, _ = struct.unpack_from(
        "<4s4H2IH", body, end_offset
    )
    comment = b"pilot fixture"
    state["body"] = b"".join(
        (
            body[:end_offset],
            struct.pack(
                "<4sQ2H2I4Q",
                b"PK\x06\x06",
                44,
                45,
                45,
                0,
                0,
                entries,
                entries,
                size,
                offset,
            ),
            struct.pack("<4sIQI", b"PK\x06\x07", 0, end_offset, 1),
            struct.pack(
                "<4s4H2IH",
                b"PK\x05\x06",
                0,
                0,
                0xFFFF,
                0xFFFF,
                0xFFFFFFFF,
                0xFFFFFFFF,
                len(comment),
            ),
            comment,
        )
    )
    manifest["archive"]["archive_bytes"] = len(state["body"])
    result = run_fetch(tmp_path, manifest)
    assert result.returncode == 0, result.stderr
    assert (end_offset, end_offset + 55) in state["requests"]


def assert_failure(tmp_path, result, message):
    assert result.returncode == 1, result.stderr
    assert message in result.stderr
    assert not (tmp_path / "fetch.json").exists()
    output = tmp_path / "output"
    assert not output.exists() or not list(output.iterdir())


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("full", "did not confirm the exact range and strong ETag"),
        ("etag", "did not confirm the exact range and strong ETag"),
        ("range", "did not confirm the exact range and strong ETag"),
        ("length", "did not confirm the exact range and strong ETag"),
        ("redirect", "returned HTTP 302"),
        ("truncated", "Truncated archive byte range"),
    ],
)
def test_rejects_unpinned_http_responses(tmp_path, pilot, mode, message):
    manifest, _, state = pilot
    state["mode"] = mode
    assert_failure(tmp_path, run_fetch(tmp_path, manifest), message)
    assert len(state["requests"]) == 1


def test_rejects_changed_directory_before_member_requests(tmp_path, pilot):
    manifest, _, state = pilot
    manifest["archive"]["central_directory_sha256"] = "0" * 64
    assert_failure(
        tmp_path, run_fetch(tmp_path, manifest), "central directory SHA-256 mismatch"
    )
    assert len(state["requests"]) == 2


def test_rejects_corrupted_archive_payload_without_publishing(tmp_path, pilot):
    manifest, _, state = pilot
    member = manifest["rows"][1]["members"]["masks"]
    offset = member["header_offset"]
    name_len, extra_len = struct.unpack_from("<HH", state["body"], offset + 26)
    last = offset + 30 + name_len + extra_len + member["compressed"] - 1
    body = bytearray(state["body"])
    body[last] ^= 1
    state["body"] = bytes(body)
    assert_failure(
        tmp_path,
        run_fetch(tmp_path, manifest),
        "F30_006.masks.npy: Member size or CRC32 mismatch",
    )


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("missing", "Staged file missing or wrong size"),
        ("size", "Staged file missing or wrong size"),
        ("crc", "Member size or CRC32 mismatch"),
        ("magic", "Member does not have NPY magic bytes"),
    ],
)
def test_rejects_wrong_staged_data_before_network(tmp_path, pilot, damage, message):
    manifest, payloads, state = pilot
    name = "F1_095.masks.npy"
    staged = tmp_path / "staged" / name
    data = payloads[name]
    if damage == "missing":
        staged.unlink()
    elif damage == "size":
        staged.write_bytes(data[:-1])
    elif damage == "crc":
        staged.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    else:
        altered = b"x" + data[1:]
        staged.write_bytes(altered)
        manifest["rows"][0]["members"]["masks"]["crc32"] = f"{zlib.crc32(altered):08x}"
    assert_failure(tmp_path, run_fetch(tmp_path, manifest), message)
    assert not state["requests"]


def test_rejects_oversized_manifest_before_network(tmp_path, pilot):
    manifest, _, state = pilot
    manifest["archive"]["archive_bytes"] = 32_000_000_000
    for member in manifest["rows"][1]["members"].values():
        member["compressed"] = 500_000_001
    assert_failure(
        tmp_path,
        run_fetch(tmp_path, manifest),
        "Archive members exceed 1000000000 compressed bytes",
    )
    assert not state["requests"]


def test_rejects_group_overlap_before_network(tmp_path, pilot):
    manifest, _, state = pilot
    manifest["rows"][1]["group"] = manifest["rows"][0]["group"]
    assert_failure(tmp_path, run_fetch(tmp_path, manifest), "group crosses splits")
    assert not state["requests"]


def test_does_not_clobber_an_existing_output(tmp_path, pilot):
    manifest, _, state = pilot
    output = tmp_path / "output"
    output.mkdir()
    protected = output / "F1_095.image.npy"
    protected.write_bytes(b"keep me")
    result = run_fetch(tmp_path, manifest)
    assert result.returncode == 1, result.stderr
    assert "Refusing to overwrite" in result.stderr
    assert protected.read_bytes() == b"keep me"
    assert set(output.iterdir()) == {protected}
    assert not state["requests"]


def test_rejects_receipt_inside_a_planned_output_file(tmp_path, pilot):
    manifest, _, state = pilot
    receipt = tmp_path / "output" / "F1_095.image.npy" / "receipt.json"
    result = run_fetch(tmp_path, manifest, receipt=receipt)
    assert_failure(tmp_path, result, "Receipt path conflicts with an output path")
    assert not state["requests"]
