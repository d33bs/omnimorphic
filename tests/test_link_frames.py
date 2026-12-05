import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _manifest(tmp_path, frames):
    rows = [{"frame": name, "group": name[0], "split": split} for name, split in frames]
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps({"rows": rows}))
    return path


def _make(directory, frame):
    directory.mkdir(exist_ok=True)
    for role in ("image", "masks"):
        (directory / f"{frame}.{role}.npy").write_bytes(frame.encode())


def _link(tmp_path, manifest, *sources, output="all"):
    command = [
        sys.executable,
        str(ROOT / "scripts/link_frames.py"),
        "--manifest",
        str(manifest),
        "--output",
        str(tmp_path / output),
    ]
    for source in sources:
        command += ["--source", str(source)]
    return subprocess.run(command, capture_output=True, text=True, timeout=30)


def test_links_every_frame_from_whichever_source_holds_it(tmp_path):
    manifest = _manifest(tmp_path, [("A_001", "train"), ("B_001", "evaluation")])
    _make(tmp_path / "one", "A_001")
    _make(tmp_path / "two", "B_001")
    result = _link(tmp_path, manifest, tmp_path / "one", tmp_path / "two")
    assert result.returncode == 0, result.stderr[-300:]
    for frame in ("A_001", "B_001"):
        for role in ("image", "masks"):
            link = tmp_path / "all" / f"{frame}.{role}.npy"
            assert link.is_symlink() and link.read_bytes() == frame.encode()


def test_first_source_wins_when_two_hold_the_same_frame(tmp_path):
    manifest = _manifest(tmp_path, [("A_001", "train"), ("B_001", "evaluation")])
    _make(tmp_path / "one", "A_001")
    _make(tmp_path / "two", "A_001")
    _make(tmp_path / "two", "B_001")
    (tmp_path / "two" / "A_001.image.npy").write_bytes(b"other")
    assert _link(tmp_path, manifest, tmp_path / "one", tmp_path / "two").returncode == 0
    assert (tmp_path / "all" / "A_001.image.npy").read_bytes() == b"A_001"


def test_reports_every_missing_frame_and_creates_nothing(tmp_path):
    manifest = _manifest(
        tmp_path, [("A_001", "train"), ("B_001", "evaluation"), ("C_001", "train")]
    )
    _make(tmp_path / "one", "A_001")
    result = _link(tmp_path, manifest, tmp_path / "one")
    assert result.returncode != 0
    assert "B_001" in result.stderr and "C_001" in result.stderr
    assert not (tmp_path / "all").exists()


def test_refuses_an_existing_output_directory(tmp_path):
    manifest = _manifest(tmp_path, [("A_001", "train"), ("B_001", "evaluation")])
    _make(tmp_path / "one", "A_001")
    _make(tmp_path / "one", "B_001")
    assert _link(tmp_path, manifest, tmp_path / "one").returncode == 0
    assert _link(tmp_path, manifest, tmp_path / "one").returncode != 0
