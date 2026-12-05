import base64
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "build_interim_summary",
    Path(__file__).parents[1] / "scripts/build_interim_summary.py",
)
assert _SPEC is not None and _SPEC.loader is not None
summary = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(summary)

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
VIEWER = "window.OfflineLocalView={load:function(){}};"


def _scene(object_id: str, root: str) -> str:
    """A minimal vtk.js scene archive with one surface and one crop outline."""
    renderer = {
        "id": f"{root}-renderer",
        "type": "vtkOpenGLRenderer",
        "calls": [],
        "dependencies": [
            {
                "id": key,
                "type": "vtkOpenGLActor",
                "dependencies": [
                    {
                        "id": f"{key}-property",
                        "type": "vtkOpenGLProperty",
                        "properties": {"representation": style},
                    }
                ],
            }
            for key, style in ((object_id, 2), (f"{root}-outline", 1))
        ],
    }
    top = {"id": root, "type": "vtkRenderWindow", "dependencies": [renderer]}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("index.json", json.dumps({"scene": top, "hashes": {}}))
    return base64.b64encode(buffer.getvalue()).decode()


def _diff(removed=0, added=0, after=8):
    return {
        "unchanged": 100,
        "removed": removed,
        "added": added,
        "relabelled": 0,
        "changed": removed + added,
        "objects_before": 8,
        "objects_after": after,
    }


def _figures(tmp_path: Path) -> Path:
    panels = [
        {"file": "raw.png", "title": "Raw image: smoothed intensity surfaces"},
        {"file": "initial.png", "title": "Initial mask", "objects": 8},
        {
            "file": "diff-a.png",
            "title": "Diff: A",
            "variant": "a",
            "pq": 0.744,
            "diff": _diff(),
        },
        {
            "file": "diff-b.png",
            "title": "Diff: B",
            "variant": "b",
            "pq": 0.154,
            "diff": _diff(removed=144220, after=1),
        },
    ]
    for index, panel in enumerate(panels):
        stem = panel["file"].removesuffix(".png")
        panel["scene"] = f"{stem}.scene.b64"
        (tmp_path / panel["file"]).write_bytes(PNG)
        (tmp_path / panel["scene"]).write_text(_scene(f"actor{index}", f"root{index}"))
    (tmp_path / "viewer.js").write_text(VIEWER)
    (tmp_path / "diff-figure.json").write_text(
        json.dumps(
            {
                "frame": "H9_002",
                "spacing_zyx_um": [2.0, 0.208, 0.208],
                "initial_pq": 0.744,
                "mesh_reduction": 0.7,
                "viewer": "viewer.js",
                "colors": {
                    "initial": [46, 204, 113],
                    "unchanged": [160, 175, 175],
                    "removed": [231, 76, 60],
                    "added": [52, 152, 255],
                    "relabelled": [255, 204, 0],
                },
                "panels": panels,
            }
        )
    )
    return tmp_path


def test_figure_section_embeds_images_and_reads_numbers_from_json(tmp_path):
    section = summary.figure_section(_figures(tmp_path))
    assert section.count("data:image/png;base64,") == 4  # self-contained page
    assert 'src="figures/' not in section and str(tmp_path) not in section
    assert "0.744" in section and "0.154" in section
    assert "144,220" in section  # removed voxels, from the JSON
    assert "8 → 1" in section  # object counts, from the JSON
    assert "no edits" in section  # an empty diff is reported as such
    assert "alt=" in section


def test_figure_section_orders_raw_then_initial_then_diffs(tmp_path):
    section = summary.figure_section(_figures(tmp_path))
    positions = [
        section.index(t) for t in ("Raw image", "Initial mask", "Diff: A", "Diff: B")
    ]
    assert positions == sorted(positions)


def test_figure_section_fails_loudly_when_a_panel_is_missing(tmp_path):
    figures = _figures(tmp_path)
    (figures / "diff-b.png").unlink()
    with pytest.raises(FileNotFoundError):
        summary.figure_section(figures)


def test_figure_section_fails_loudly_when_a_scene_is_missing(tmp_path):
    figures = _figures(tmp_path)
    (figures / "diff-b.scene.b64").unlink()
    with pytest.raises(FileNotFoundError):
        summary.figure_section(figures)


def test_figure_section_is_interactive_with_one_shared_viewer(tmp_path):
    section = summary.figure_section(_figures(tmp_path))
    assert section.count(VIEWER) == 1  # the 1 MB viewer ships once, not per panel
    for stem in ("raw", "initial", "diff-a", "diff-b"):
        assert f'type="checkbox" data-vtk-layer="{stem}"' in section
    assert section.count('id="vtk-overlay"') == 1
    assert section.count('id="vtk-data-overlay"') == 1
    assert 'id="vtk-link"' not in section
    for action in ("in", "out", "reset"):
        assert f'data-vtk-zoom="{action}"' in section
    assert 'data-vtk-view="top"' in section and 'data-vtk-view="oblique"' in section
    assert "drag" in section.lower()  # tells the reader how to use it


def test_figure_section_keeps_still_images_outside_the_viewer_mount(tmp_path):
    section = summary.figure_section(_figures(tmp_path))
    assert 'id="vtk-overlay"></div>' in section  # the loader can clear this safely
    assert '<details id="vtk-stills" open>' in section
    assert section.index('id="vtk-stills"') < section.index("<img")


def test_figure_section_says_the_meshes_are_simplified(tmp_path):
    section = summary.figure_section(_figures(tmp_path))
    assert "70%" in section  # mesh_reduction 0.7, read from the JSON


def test_figure_section_refuses_scenes_that_share_object_ids(tmp_path):
    # Shared ids make a later viewer on the page break while earlier ones look fine.
    figures = _figures(tmp_path)
    (figures / "diff-b.scene.b64").write_text(_scene("actor0", "other-root"))
    with pytest.raises(ValueError, match="share object id"):
        summary.figure_section(figures)


def test_figure_section_strips_trailing_space_from_inlined_viewer_comments(tmp_path):
    figures = _figures(tmp_path)
    source = figures / "viewer.js"
    viewer = f"{VIEWER}\n// label outline \t\n"
    source.write_text(viewer)

    section = summary.figure_section(figures)

    assert "// label outline\n" in section
    assert source.read_text() == viewer


def test_image_consistency_reports_local_results_from_run_snapshot():
    snapshot = Path(__file__).parents[1] / "reports/image-consistency.json"
    section = summary.image_consistency_section(snapshot)

    assert "3 development frames and 8 additional training-archive frames" in section
    assert "179 regions" in section and "1,172 candidates" in section
    assert "F11_065" in section and "2 reference nuclei" in section
    assert "<td>67 / 3 / 32</td>" in section  # default grow
    assert "<td>70 / 6 / 26</td>" in section  # per-image baseline-fit grow
    assert "<td>+0.121</td><td>+0.060</td>" in section
    assert "<td>+0.174</td><td>+0.060</td>" in section
    assert "69 / 1 / 34" in section and "74 / 1 / 29" in section
    assert "Random grow would also pass" in section
    assert "not whole-volume improvement" in section
    assert "not independent embryos" in section
    assert 'href="image-consistency.json"' in section


def _part2_metrics(tmp_path):
    pilot = {
        "engineering_only": True,
        "mean_oracle_gain": 0.1573,
        "headroom": "high",
        "groups": {"g1": {"frames": 4, "mean_oracle_gain": 0.1573}},
        "runtime": {"gpu": "NVIDIA B300 SXM6 PC"},
        "frames": [
            {
                "frame": "H4_015",
                "oracle_gain": 0.302,
                "baseline": {
                    "objects": 26,
                    "pq": 0.375,
                    "fp": 15,
                    "missed_entirely": 0,
                    "merges": 2,
                },
                "oracle": {"pq": 0.678},
            }
        ],
    }
    scorers = {
        "engineering_only": True,
        "test": {
            "methods": {
                key: {
                    "pq": value,
                    "images": [
                        {"image_id": "F46_112", "pq": 0.0},
                        {"image_id": "H4_015", "pq": 0.375},
                        {"image_id": "T1_005", "pq": 0.072},
                    ],
                }
                for key, value in (
                    ("E0", 0.149),
                    ("E1", 0.137),
                    ("E2", 0.082),
                    ("E3", 0.126),
                    ("E4", 0.0),
                    ("E5", 0.336),
                )
            }
        },
    }
    pilot_path = tmp_path / "pilot.json"
    scorer_path = tmp_path / "scorers.json"
    pilot_path.write_text(json.dumps(pilot))
    scorer_path.write_text(json.dumps(scorers))
    return summary.segmenter_section(pilot_path, scorer_path)


def test_part2_section_reports_headroom_and_scorer_failure(tmp_path):
    section = _part2_metrics(tmp_path)
    assert "+0.157" in section and "0.149" in section and "0.082" in section
    assert "0.000" in section and "0.336" in section
    assert "segmenter-scorers-102/report.html" in section
    assert "threshold 0" in section
    assert "segmenter-scorers-138" not in section


FRAMES = ["F46_112", "H4_015", "T1_005", "F28_005", "M14_014", "O_636"]
PQ = {
    "E0": [0.0, 0.375, 0.072, 0.0, 0.183, 0.0],
    "E2": [0.0, 0.246, 0.0, 0.0, 0.117, 0.0],
    "E4": [0.029, 0.306, 0.144, 0.0, 0.127, 0.0],
    "E5": [0.026, 0.678, 0.304, 0.0, 0.441, 0.0],
}
MATCHED = [0, 11, 3, 0, 6, 0]  # reference nuclei the unedited baseline matched


def _dw_metrics(low, high, mean=-0.0041):
    methods = {
        key: {
            "pq": round(sum(values) / len(values), 6),
            "images": [
                {"image_id": frame, "pq": value, "tp": tp}
                for frame, value, tp in zip(FRAMES, values, MATCHED, strict=True)
            ],
        }
        for key, values in PQ.items()
    }
    return {
        "engineering_only": True,
        "test": {
            "methods": methods,
            "paired": {
                "E4_minus_E0": {"mean": mean, "bootstrap_95_ci": [low, high]},
                "E4_minus_E2": {"mean": 0.0405, "bootstrap_95_ci": [0.008, 0.080]},
            },
        },
    }


def _delete_weighted(tmp_path, low, high):
    path = tmp_path / "delete-weighted.json"
    path.write_text(json.dumps(_dw_metrics(low, high)))
    return path


def _part2_with_delete_weighted(tmp_path, low, high):
    _part2_metrics(tmp_path)
    return summary.segmenter_section(
        tmp_path / "pilot.json",
        tmp_path / "scorers.json",
        delete_weighted_metrics=_delete_weighted(tmp_path, low, high),
    )


def test_part2_reports_the_delete_weighted_run_without_overclaiming(tmp_path):
    section = _part2_with_delete_weighted(tmp_path, -0.042, 0.036)
    assert "segmenter-scorers-138/report.html" in section
    assert "jobs 110 and 138" in section
    assert "0.101" in section and "0.105" in section and "-0.004" in section
    assert "[-0.042, +0.036]" in section
    assert "6 test frames" in section
    assert "M14_014 0.127" in section
    assert "includes zero" in section and "excludes zero" not in section
    assert "has not been shown to beat doing nothing" in section


def test_part2_counts_frames_the_segmenter_could_not_match_from_the_data(tmp_path):
    section = _part2_with_delete_weighted(tmp_path, -0.042, 0.036)
    assert "matched no reference nucleus on 3 of 6 test frames" in section
    assert "cannot add a missing nucleus" in section


def test_part2_says_when_the_interval_excludes_zero(tmp_path):
    section = _part2_with_delete_weighted(tmp_path, 0.020, 0.090)
    assert "excludes zero" in section and "includes zero" not in section
    assert "beats doing nothing" in section
    assert "has not been shown to beat" not in section


def test_part2_says_when_the_predictive_scorer_is_worse(tmp_path):
    section = _part2_with_delete_weighted(tmp_path, -0.090, -0.020)
    assert "worse than doing nothing" in section
    assert "has not been shown to beat" not in section


def test_headline_without_the_second_run_keeps_the_original_wording():
    text = summary.part2_headline(0.157, None)
    assert "0.157" in text and "all of them still scored worse" in text
    assert 'href="#part2"' in text


def test_headline_reports_both_scorer_runs_and_does_not_say_all_were_worse():
    text = summary.part2_headline(0.157, _dw_metrics(-0.042, 0.036))
    assert "16 steps" in text and "0.101" in text and "0.105" in text
    assert "[-0.042, +0.036]" in text and "over 6 test frames" in text
    assert "not distinguishable from no change" in text
    assert "no scorer shown to capture it" in text
    assert "all of them still scored worse" not in text
    assert 'href="#part2"' in text


def test_headline_follows_the_interval_when_it_is_above_or_below_zero():
    above = summary.part2_headline(0.157, _dw_metrics(0.020, 0.090))
    assert "above zero" in above and "not a held-out result" in above
    assert "no scorer shown to capture it" not in above
    below = summary.part2_headline(0.157, _dw_metrics(-0.090, -0.020))
    assert "below zero" in below and "no scorer that captures it" in below
