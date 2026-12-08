"""Pin, verify, and check the public input bundle for the report build.

The page in ``reports/`` is generated from gitignored run artifacts, so a fresh
checkout cannot rebuild it. This script pins the exact files the builder reads
into a small, deterministic tar.gz for a public GitHub release asset, verifies a
downloaded archive against the pinned manifest, and checks that a rebuild from
pinned inputs reproduces the tracked page. See ``docs/reports.md``.
"""

import argparse
import contextlib
import gzip
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

# Files under artifacts/ that scripts/build_interim_summary.py reads. Keep this
# list equal to what the builder touches; test_report_inputs.py enforces that.
INPUT_FILES = (
    "artifacts/boundary-bbbc050/results-frozen.json",
    "artifacts/cellpose-job-112/metrics.json",
    "artifacts/segmenter-baseline-job90/pilot/metrics.json",
    "artifacts/segmenter-scorers-102/scorer-metrics.json",
    "artifacts/segmenter-scorers-138/scorer-metrics.json",
    "artifacts/segmenter-wide-144/candidates/candidates-summary.json",
    "artifacts/segmenter-wide-144/final/final/metrics.json",
    "artifacts/segmenter-wide-148/scorer-metrics.json",
    "artifacts/segmenter-wide-148/scorers.safetensors.training.json",
    "artifacts/segmenter-wide-165/scorer-metrics.json",
    "artifacts/segmenter-wide-165/scorers.safetensors.training.json",
    "artifacts/segmenter-wide-167/records-scorers-51.json",
    "artifacts/segmenter-wide-167/records-scorers-9.json",
    "artifacts/segmenter-wide-169/scorer-metrics.json",
    "artifacts/segmenter-wide-183/metrics-boundary-scorers-w9.json",
    "artifacts/segmenter-wide-calibration/metrics-cal-scorers-w11k.json",
    "artifacts/segmenter-wide-calibration/metrics-cal-scorers-w51.json",
    "artifacts/segmenter-wide-calibration/metrics-cal-scorers-w9.json",
    "artifacts/segmenter-wide-calibration/metrics-scorers-w11k.json",
    "artifacts/segmenter-wide-calibration/metrics-scorers-w51.json",
    "artifacts/segmenter-wide-calibration/metrics-scorers-w9.json",
    "artifacts/segmenter-wide-calibration/records-cal-scorers-w11k.json",
    "artifacts/segmenter-wide-calibration/records-cal-scorers-w51.json",
    "artifacts/segmenter-wide-calibration/records-cal-scorers-w9.json",
    "artifacts/segmenter-wide-calibration/renderer-scorers-w11k.json",
    "artifacts/segmenter-wide-calibration/renderer-scorers-w51.json",
    "artifacts/segmenter-wide-calibration/renderer-scorers-w9.json",
    "artifacts/sunk-train-pilot-69/checkpoint.pt",
    "artifacts/sunk-train-pilot-69/example-H9_002/run.json",
    "artifacts/sunk-train-pilot-69/weights.safetensors",
    "artifacts/sunk-train-pilot-69/development-metrics.json",
    "artifacts/sunk-train-pilot-69/remote.sha256",
    "artifacts/sunk-train-pilot-69/sacct.txt",
    "artifacts/sunk-train-pilot-69/storage.json",
    "artifacts/sunk-train-pilot-69/verified-training.json",
    "artifacts/sunk-train-pilot-69/verified.json",
    "artifacts/sunk-train-pilot-69-audit/failure-diagnostics.json",
    "artifacts/sunk-train-pilot-69-audit/split-audit.json",
    "artifacts/sunk-train-pilot-69-audit/training-targets.json",
    "artifacts/threshold-baseline-later-stage.json",
    "artifacts/world-model-148/inference-verified.json",
)
LEAK_PATTERN = re.compile(r"/Users/|/mnt/home")
TIMESTAMP = re.compile(r"generated \d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
SCOPE = (
    "JSON result, record, and receipt files from the published SUNK runs; "
    "no microscope images. Derived from the public BlastoSPIM 1.0 training "
    "archive (CC0) and CC BY 3.0 BBBC050 test results."
)


def _touched_touch(original, touched: set):
    """Wrap a Path read method so every file the builder reads is recorded."""

    def inner(self, *args, **kwargs):
        with contextlib.suppress(Exception):
            touched.add(str(self.resolve()))
        return original(self, *args, **kwargs)

    return inner


def _exists_touch(original, touched: set):
    """Wrap Path.exists so existence-only evidence requirements are recorded."""

    def inner(self, *args, **kwargs):
        with contextlib.suppress(Exception):
            touched.add(str(self.resolve()))
        return original(self, *args, **kwargs)

    return inner


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _git_state() -> str:
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else "unavailable"


def collect(root: Path, output: Path) -> None:
    """Write the deterministic input archive and the pinned manifest beside it."""
    missing = [name for name in INPUT_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing pinned inputs: {missing}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with (
        output.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as packed,
        tarfile.open(fileobj=packed, mode="w", format=tarfile.PAX_FORMAT) as source,
    ):
        for name in INPUT_FILES:
            info = source.gettarinfo(str(root / name), arcname=name)
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            source.addfile(info, (root / name).open("rb"))
    entries = [
        {
            "path": name,
            "bytes": (root / name).stat().st_size,
            "sha256": _sha256(root / name),
        }
        for name in INPUT_FILES
    ]
    manifest = {
        "revision": _git_state(),
        "generated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": SCOPE,
        "extraction_root": ".",
        "archive_sha256": _sha256(output),
        "archive_bytes": output.stat().st_size,
        "files": entries,
    }
    manifest_path = output.with_suffix(".json")
    with manifest_path.open("x") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")


def _check_member(member: tarfile.TarInfo) -> None:
    if member.isdir() or member.islnk() or member.issym() or not member.isfile():
        raise ValueError(
            f"archive member is not a regular file and was refused: {member.name}"
        )
    target = Path(member.name)
    if target.is_absolute() or ".." in target.parts:
        raise ValueError(f"archive member escapes the extraction root: {member.name}")


def verify(archive: Path, manifest_path: Path, destination: Path) -> None:
    """Verify an archive against the pinned manifest, then extract it freshly."""
    if destination.exists():
        raise FileExistsError(destination)
    document = json.loads(manifest_path.read_text())
    size = archive.stat().st_size
    if size != document["archive_bytes"]:
        raise ValueError(
            f"archive size mismatch: {size} vs {document['archive_bytes']}"
        )
    digest = _sha256(archive)
    if digest != document["archive_sha256"]:
        raise ValueError(f"archive sha256 mismatch: {digest}")
    with tarfile.open(archive) as source:
        members = source.getmembers()
        for member in members:
            _check_member(member)
        names = {member.name for member in members}
        if names != set(INPUT_FILES):
            raise ValueError(
                f"archive members differ from the pinned list: {names ^ set(INPUT_FILES)}"
            )
        destination.mkdir(parents=True)
        for member in members:
            data = source.extractfile(member)
            assert data is not None
            extracted = destination / member.name
            extracted.parent.mkdir(parents=True, exist_ok=True)
            extracted.write_bytes(data.read())
            extracted.chmod(0o644)
    expected = {entry["path"]: entry["sha256"] for entry in document["files"]}
    for name in INPUT_FILES:
        path = destination / name
        if not path.is_file():
            raise ValueError(f"extraction lost {name}")
        if _sha256(path) != expected[name]:
            raise ValueError(f"sha256 mismatch for {name}")


GIT_STATE = re.compile(r"(\d+) commit\(s\), (\d+) uncommitted change\(s\)")


def check_built(fresh: Path, tracked: Path) -> None:
    """Compare a rebuild against the tracked page, ignoring volatile provenance.

    The tracked page must have been built from a clean tree, so its own
    provenance note is committed once and CI checks only real content.
    """
    fresh_text, tracked_text = fresh.read_text(), tracked.read_text()
    state = GIT_STATE.search(tracked_text)
    if state is None or int(state.group(2)) > 0:
        raise ValueError(
            "tracked report was built from a dirty tree; rebuild it from a "
            "committed, clean tree and commit that page before checking"
        )
    for pattern in (TIMESTAMP, GIT_STATE):
        fresh_text, tracked_text = (
            pattern.sub(" <VOLATILE> ", fresh_text),
            pattern.sub(" <VOLATILE> ", tracked_text),
        )
    if fresh_text != tracked_text:
        raise ValueError(
            "rebuilt report differs from the tracked page beyond its provenance"
        )


def leak_scan(pages: Iterable[Path]) -> None:
    """Fail when a published page carries a private path."""
    leaks = [
        f"{page.name}: {match.group(0)!r}"
        for page in pages
        for match in LEAK_PATTERN.finditer(page.read_text())
    ]
    if leaks:
        raise ValueError(f"published pages contain private paths: {leaks}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    grab = commands.add_parser("collect", help="write the input archive and manifest")
    grab.add_argument("--archive", type=Path, required=True, help="new .tar.gz path")
    check = commands.add_parser("verify", help="verify and extract a release asset")
    check.add_argument("--archive", type=Path, required=True)
    check.add_argument(
        "--manifest", type=Path, default=Path("scripts/report_inputs.json")
    )
    check.add_argument("--dest", type=Path, required=True, help="fresh extraction root")
    built = commands.add_parser("check-built", help="rebuild vs tracked page")
    built.add_argument("--fresh", type=Path, required=True)
    built.add_argument("--tracked", type=Path, required=True)
    scan = commands.add_parser("leak-scan", help="scan built pages for private paths")
    scan.add_argument(
        "--root", type=Path, required=True, help="directory of built pages"
    )
    args = parser.parse_args()
    if args.command == "collect":
        collect(Path.cwd(), args.archive)
    elif args.command == "verify":
        verify(args.archive, args.manifest, args.dest)
    elif args.command == "check-built":
        check_built(args.fresh, args.tracked)
    else:
        leak_scan(
            p
            for p in args.root.rglob("*")
            if p.is_file() and p.suffix in (".html", ".json")
        )


if __name__ == "__main__":
    sys.exit(main())
