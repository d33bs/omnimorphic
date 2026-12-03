"""Tests for publishing bounded, dated report snapshots into the repository."""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from omnimorphic.publish import build_index, summarize_for_report, write_summary_report


def _init_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "a@b.c"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=root, check=True)
    (root / "f.txt").write_text("x")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)


def test_summarize_trims_long_lists_and_preserves_aggregates():
    data = {
        "test": {
            "methods": {
                "E0": {"pq": 0.5, "images": [{"image_id": f"i{i}"} for i in range(500)]}
            }
        },
        "candidate_regions": [{"region_id": f"r{i}"} for i in range(5000)],
        "counts": {"proposed": {"split": 5000}},
    }
    trimmed = summarize_for_report(data, max_items=10)
    assert len(trimmed["candidate_regions"]) == 10
    assert trimmed["candidate_regions_total_count"] == 5000
    assert trimmed["candidate_regions_truncated"] is True
    assert len(trimmed["test"]["methods"]["E0"]["images"]) == 10
    assert trimmed["test"]["methods"]["E0"]["images_total_count"] == 500
    assert trimmed["counts"]["proposed"]["split"] == 5000
    assert trimmed["test"]["methods"]["E0"]["pq"] == 0.5


def test_summarize_leaves_short_lists_untouched():
    data = {"a": [1, 2, 3]}
    trimmed = summarize_for_report(data, max_items=10)
    assert trimmed == {"a": [1, 2, 3]}
    assert "a_total_count" not in trimmed


def test_write_summary_report_bounds_size_and_records_metadata(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _init_repo(tmp_path)
    source = tmp_path / "evaluation.json"
    big = {
        "test": {
            "methods": {
                "E0": {
                    "pq": 0.1,
                    "specimen_pq": {"a": 0.1},
                    "images": [{"image_id": f"i{i}", "pq": 0.1} for i in range(2000)],
                }
            },
            "paired": {},
        }
    }
    source.write_text(json.dumps(big))
    subprocess.run(["git", "add", "evaluation.json"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "add source"], cwd=tmp_path, check=True
    )
    destination = tmp_path / "reports" / "slug"
    metadata = write_summary_report(
        source,
        destination,
        title="Example",
        command=["omnimorphic", "demo"],
        config={"seed": "0"},
        max_items=25,
    )
    summary = json.loads((destination / "summary.json").read_text())
    assert len(summary["test"]["methods"]["E0"]["images"]) == 25
    assert summary["test"]["methods"]["E0"]["images_total_count"] == 2000
    assert (destination / "summary.json").stat().st_size < 50_000
    html = (destination / "report.html").read_text()
    assert "Example" in html
    recorded = json.loads((destination / "metadata.json").read_text())
    assert recorded == metadata
    assert metadata["command"] == ["omnimorphic", "demo"]
    assert metadata["config"] == {"seed": "0"}
    assert metadata["git_revision"] and not metadata["git_revision"].endswith("-dirty")
    datetime.strptime(metadata["generated_at"], "%Y-%m-%dT%H:%M:%SZ")


def test_write_summary_report_flags_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _init_repo(tmp_path)
    (tmp_path / "f.txt").write_text("changed")
    source = tmp_path / "evaluation.json"
    source.write_text(json.dumps({"test": {"methods": {"E0": {"pq": 1.0}}}}))
    metadata = write_summary_report(
        source,
        tmp_path / "reports" / "slug",
        title="Example",
        command=["x"],
        config={},
    )
    assert metadata["git_revision"].endswith("-dirty")


def test_write_summary_report_overwrites_previous_slug(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _init_repo(tmp_path)
    destination = tmp_path / "reports" / "slug"
    first = tmp_path / "first.json"
    first.write_text(json.dumps({"test": {"methods": {"E0": {"pq": 0.1}}}}))
    write_summary_report(first, destination, title="First", command=["x"], config={})
    assert "First" in (destination / "report.html").read_text()
    second = tmp_path / "second.json"
    second.write_text(json.dumps({"test": {"methods": {"E0": {"pq": 0.9}}}}))
    write_summary_report(second, destination, title="Second", command=["y"], config={})
    html = (destination / "report.html").read_text()
    assert "Second" in html and "First" not in html
    assert len(list(destination.iterdir())) == 3


def test_write_summary_report_writes_data_page_when_not_an_evaluation(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    _init_repo(tmp_path)
    source = tmp_path / "audit.json"
    source.write_text(json.dumps({"kind": "audit", "note": "hello world"}))
    destination = tmp_path / "reports" / "audit"
    metadata = write_summary_report(
        source, destination, title="Audit", command=["x"], config={}
    )
    assert metadata["kind"] == "data"
    html = (destination / "report.html").read_text()
    assert "Audit" in html and "hello world" in html
    assert (destination / "summary.json").exists()


def test_build_index_lists_slugs_sorted_by_recency(tmp_path):
    root = tmp_path / "reports"
    for slug, when in (
        ("old", "2020-01-01T00:00:00Z"),
        ("new", "2024-01-01T00:00:00Z"),
    ):
        directory = root / slug
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text(
            json.dumps(
                {
                    "slug": slug,
                    "generated_at": when,
                    "title": slug,
                    "command": [],
                    "config": {},
                    "git_revision": "abc",
                }
            )
        )
        (directory / "report.html").write_text("<html></html>")
    build_index(root)
    html = (root / "index.html").read_text()
    assert html.index("new") < html.index("old")
    assert 'href="new/report.html"' in html


def test_build_index_links_summary_page_when_present(tmp_path):
    root = tmp_path / "reports"
    directory = root / "slug"
    directory.mkdir(parents=True)
    (directory / "metadata.json").write_text(
        json.dumps({"slug": "slug", "generated_at": "2024-01-01T00:00:00Z"})
    )
    build_index(root)
    assert "summary.html" not in (root / "index.html").read_text()
    (root / "summary.html").write_text("<html></html>")
    build_index(root)
    html = (root / "index.html").read_text()
    assert 'href="summary.html"' in html
    assert html.index("summary.html") < html.index("slug/report.html")


def test_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _init_repo(tmp_path)
    source = tmp_path / "evaluation.json"
    source.write_text(json.dumps({"test": {"methods": {"E0": {"pq": 1.0}}}}))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "omnimorphic.publish",
            "--input",
            str(source),
            "--root",
            str(tmp_path / "reports"),
            "--slug",
            "demo",
            "--title",
            "Demo",
            "--command",
            "omnimorphic demo",
            "--config",
            "seed=0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (tmp_path / "reports" / "demo" / "report.html").exists()
    assert (tmp_path / "reports" / "index.html").exists()
    metadata = json.loads((tmp_path / "reports" / "demo" / "metadata.json").read_text())
    assert metadata["config"] == {"seed": "0"}
