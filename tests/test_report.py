"""Tests for the standalone evaluation report."""

import hashlib
import json
import subprocess
import sys

from omnimorphic.report import write_report


def test_existing_artifact(tmp_path):
    source = tmp_path / "evaluation.json"
    source.write_text(
        json.dumps(
            {
                "engineering_only": True,
                "test": {
                    "methods": {
                        "E2": {"pq": 0, "specimen_pq": {"A": 0}},
                        "E4": {
                            "pq": 0.000327,
                            "specimen_pq": {"A": 0.000327},
                            "images": [{"image_id": "A", "fp": 3887}],
                        },
                    },
                    "paired": {"E4_minus_E2": {"mean": 0.000327}},
                    "risk_coverage": [{"coverage": 1, "error_rate": 0.5}],
                },
            }
        )
    )
    output = tmp_path / "report.html"
    write_report(source, output)
    html = output.read_text()
    assert source.name in html
    assert hashlib.sha256(source.read_bytes()).hexdigest() in html
    assert "Engineering only" in html
    assert "E4 - E2" in html
    assert "0.000327" in html
    assert "3887" in html
    assert "not a global" in html
    assert "<polyline" in html
    assert "Centered at zero" in html
    assert "<script" not in html
    assert "http://" not in html and "https://" not in html


def test_pilot_and_escaping(tmp_path):
    source = tmp_path / "pilot.json"
    source.write_text(
        json.dumps(
            {
                "kind": "native_volume_oracle_pilot",
                "engineering_only": True,
                "test": {
                    "methods": {
                        "E0": {
                            "pq": 0.2,
                            "specimen_pq": {"<img src=x>": 0.2},
                            "images": [],
                        },
                        "E5": {
                            "pq": 0.3,
                            "specimen_pq": {"<img src=x>": 0.3},
                            "images": [],
                        },
                    },
                    "comparisons": {"E5_minus_E0": {"mean": 0.1}},
                },
                "provenance": {"note": "<script>alert(1)</script>"},
            }
        )
    )
    output = tmp_path / "out.html"
    write_report(source, output)
    html = output.read_text()
    assert "E5 - E0" in html and "+0.100000" in html
    assert "Paired specimen differences" in html
    assert "&lt;img src=x&gt;" in html
    assert "&lt;script&gt;" in html
    assert "<script" not in html
    assert "not deployable" in html


def test_cli(tmp_path):
    source = tmp_path / "in.json"
    source.write_text(json.dumps({"test": {"methods": {"E0": {"pq": 0.5}}}}))
    output = tmp_path / "out.html"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "omnimorphic.report",
            "--input",
            str(source),
            "--output",
            str(output),
        ],
        check=True,
    )
    assert output.exists()
