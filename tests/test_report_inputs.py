import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "collect_report_inputs",
    Path(__file__).parents[1] / "scripts/collect_report_inputs.py",
)
assert _SPEC is not None and _SPEC.loader is not None
inputs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(inputs)

# These tests need the pinned run artifacts, which are gitignored. CI extracts
# them for the Pages build; the plain test job skips here.
pytestmark = pytest.mark.skipif(
    not all((Path.cwd() / rel).is_file() for rel in inputs.INPUT_FILES),
    reason="pinned input bundle is not present; extract it with scripts/collect_report_inputs.py",
)


def _collect(tmp_path: Path) -> tuple[Path, Path]:
    archive = tmp_path / "inputs.tar.gz"
    inputs.collect(Path.cwd(), archive)
    return archive, archive.with_suffix(".json")


def _manifest_for(archive: Path, manifest: Path, tmp_path: Path) -> Path:
    """A manifest that passes the outer checks for an existing archive."""
    document = json.loads(manifest.read_text())
    document["archive_sha256"] = hashlib.file_digest(
        archive.open("rb"), "sha256"
    ).hexdigest()
    document["archive_bytes"] = archive.stat().st_size
    path = tmp_path / f"manifest-{archive.name}.json"
    path.write_text(json.dumps(document, indent=2) + "\n")
    return path


def test_the_pinned_list_is_exactly_what_the_builder_reads(tmp_path):
    import importlib.util as il

    spec = il.spec_from_file_location(
        "bis", Path(__file__).parents[1] / "scripts/build_interim_summary.py"
    )
    assert spec is not None and spec.loader is not None
    builder = il.module_from_spec(spec)
    spec.loader.exec_module(builder)
    figures = tmp_path / "figures"
    figures.symlink_to(Path("reports/figures").resolve(), target_is_directory=True)
    (tmp_path / "image-consistency.json").symlink_to(
        Path("reports/image-consistency.json").resolve()
    )
    touched: set[str] = set()
    original: dict = {}
    for name in ("read_bytes", "read_text", "open"):
        original[name] = getattr(Path, name)
        setattr(Path, name, inputs._touched_touch(original[name], touched))
    original["exists"] = Path.exists
    setattr(Path, "exists", inputs._exists_touch(original["exists"], touched))
    try:
        builder.build(
            Path("artifacts/sunk-train-pilot-69"),
            Path("artifacts/sunk-train-pilot-69-audit"),
            tmp_path / "summary.html",
        )
    finally:
        for name, fn in original.items():
            setattr(Path, name, fn)
    needed = {p for p in touched if "/artifacts/" in p}
    assert needed == {str(Path.cwd() / rel) for rel in inputs.INPUT_FILES}


def test_collect_writes_a_deterministic_archive_and_matching_manifest(tmp_path):
    first, manifest_path = _collect(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    second = tmp_path / "again.tar.gz"
    inputs.collect(Path.cwd(), second)
    assert first.stat().st_size == second.stat().st_size
    assert hashlib.file_digest(first.open("rb"), "sha256").hexdigest() == (
        hashlib.file_digest(second.open("rb"), "sha256").hexdigest()
    )
    listed = {entry["path"] for entry in manifest["files"]}
    assert listed == set(inputs.INPUT_FILES)
    assert manifest["archive_sha256"] == (
        hashlib.file_digest(first.open("rb"), "sha256").hexdigest()
    )
    assert manifest["archive_bytes"] == first.stat().st_size
    assert manifest["extraction_root"] == "."
    with tarfile.open(first) as source:
        members = source.getnames()
    assert set(members) == set(inputs.INPUT_FILES)


def _poison(archive: Path, target: Path, mutate) -> None:
    with (
        tarfile.open(archive) as source,
        tarfile.open(target, "w:gz") as out,
    ):
        for member in source.getmembers():
            data = source.extractfile(member)
            body = io.BytesIO(data.read()) if data is not None else io.BytesIO(b"")
            mutate(member)
            out.addfile(member, body)


def _mutate_name(member: tarfile.TarInfo) -> None:
    if member.name.endswith("storage.json"):
        member.name = "../evil.json"


def _mutate_type(member: tarfile.TarInfo) -> None:
    if member.name.endswith("storage.json"):
        member.type = tarfile.SYMTYPE
        member.linkname = "/etc/passwd"
        member.size = 0


def test_verify_rejects_a_traversal_member(tmp_path):
    archive, manifest = _collect(tmp_path)
    poison = tmp_path / "poison.tar.gz"
    _poison(archive, poison, _mutate_name)
    with pytest.raises(ValueError, match="escapes"):
        inputs.verify(
            poison, _manifest_for(poison, manifest, tmp_path), tmp_path / "out"
        )


def test_verify_rejects_non_regular_members(tmp_path):
    archive, manifest = _collect(tmp_path)
    poison = tmp_path / "links.tar.gz"
    _poison(archive, poison, _mutate_type)
    with pytest.raises(ValueError, match="regular file"):
        inputs.verify(
            poison, _manifest_for(poison, manifest, tmp_path), tmp_path / "out"
        )


def test_verify_extracts_a_matching_bundle_and_catches_file_corruption(tmp_path):
    archive, manifest = _collect(tmp_path)
    destination = tmp_path / "extracted"
    inputs.verify(archive, manifest, destination)
    relative = next(iter(inputs.INPUT_FILES))
    restored = destination / relative
    assert restored.is_file() and restored.stat().st_size > 0
    document = json.loads(manifest.read_text())
    for entry in document["files"]:
        if entry["path"] == relative:
            entry["sha256"] = "0" * 64
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(document, indent=2) + "\n")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        inputs.verify(archive, broken, tmp_path / "out2")


def test_verify_refuses_a_size_mismatch(tmp_path):
    archive, manifest = _collect(tmp_path)
    document = json.loads(manifest.read_text())
    document["archive_bytes"] += 1
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(document, indent=2) + "\n")
    with pytest.raises(ValueError, match="size mismatch"):
        inputs.verify(archive, broken, tmp_path / "out3")


def test_check_built_ignores_volatile_provenance_but_not_the_content(tmp_path):
    fresh, tracked = tmp_path / "fresh.html", tmp_path / "tracked.html"
    tracked.write_text(
        "Interim, generated 2026-12-08T04:31:44Z, shared (17 commit(s), "
        "0 uncommitted change(s)), no container digest.<h1>report</h1>"
    )
    fresh.write_text(
        tracked.read_text()
        .replace("2026-12-08T04:31:44Z", "2100-01-01T00:00:00Z")
        .replace("17 commit(s)", "99 commit(s)")
    )
    inputs.check_built(fresh, tracked)
    fresh.write_text(tracked.read_text().replace("<h1>report</h1>", "<h1>other</h1>"))
    with pytest.raises(ValueError, match="beyond its provenance"):
        inputs.check_built(fresh, tracked)


def test_check_built_refuses_a_page_built_from_a_dirty_tree(tmp_path):
    tracked = tmp_path / "tracked.html"
    fresh = tmp_path / "fresh.html"
    fresh.write_text("anything")
    tracked.write_text(
        "Interim, generated 2026-12-08T04:31:44Z, shared (17 commit(s), "
        "1 uncommitted change(s))."
    )
    with pytest.raises(ValueError, match="dirty tree"):
        inputs.check_built(tmp_path / "fresh.html", tracked)


def test_leak_scan_reports_private_paths(tmp_path):
    page = tmp_path / "page.html"
    page.write_text("<p>fine</p>")
    inputs.leak_scan({page})
    page.write_text("<p>/Users/alice/secret</p>")
    with pytest.raises(ValueError, match="private path"):
        inputs.leak_scan({page})
