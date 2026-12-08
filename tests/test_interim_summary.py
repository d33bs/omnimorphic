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
    assert (
        'href="https://github.com/d33bs/omnimorphic/blob/main/reports/'
        'image-consistency.json"' in section
    )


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


WIDE_PQ = {
    "E0": [0.217, 0.548, 0.357, 0.269, 0.454, 0.012],
    "E2": [0.062, 0.0, 0.357, 0.358, 0.0, 0.0],
    "E4": [0.187, 0.531, 0.428, 0.298, 0.484, 0.014],
    "E5": [0.380, 0.715, 0.715, 0.479, 0.611, 0.046],
}


def _wide_scorers(low=-0.012, high=0.042, mean=0.0143):
    methods = {
        key: {
            "pq": round(sum(values) / len(values), 6),
            "images": [
                {"image_id": frame, "pq": value, "tp": 1}
                for frame, value in zip(FRAMES, values, strict=True)
            ],
        }
        for key, values in WIDE_PQ.items()
    }
    return {
        "engineering_only": True,
        "test": {
            "methods": methods,
            "paired": {
                "E4_minus_E0": {"mean": mean, "bootstrap_95_ci": [low, high]},
                "E4_minus_E2": {"mean": 0.19, "bootstrap_95_ci": [0.1, 0.3]},
            },
        },
    }


def _wide_candidates(proceed=True):
    def entry(steps, mean):
        return {"steps": steps, "mean_pq": mean, "mean_oracle_pq": mean + 0.1}

    return {
        "reference": "a9-s500",
        "margin": 0.05,
        "best": "w-s6000",
        "best_steps": 6000,
        "gain": 0.405,
        "proceed": proceed,
        "frames": ["F19_071", "F30_006", "M3_006"],
        "candidates": {
            "a9-s500": entry(500, 0.110),
            "w-s500": entry(500, 0.229),
            "w-s2000": entry(2000, 0.252),
            "w-s6000": entry(6000, 0.515),
        },
    }


def _wide_final():
    pqs = [0.411, 0.217, 0.548, 0.357, 0.282, 0.454, 0.012]
    names = ["F30_006", *FRAMES]
    return {
        "engineering_only": True,
        "frames": [
            {"frame": n, "baseline": {"pq": p}} for n, p in zip(names, pqs, strict=True)
        ],
    }


def _wide_section(low=-0.012, high=0.042, proceed=True):
    return summary.wide_segmenter_section(
        _wide_candidates(proceed),
        _wide_final(),
        _dw_metrics(-0.042, 0.036),
        _wide_scorers(low, high),
    )


def test_wide_section_shows_the_rule_the_settings_and_the_gain():
    section = _wide_section()
    assert "jobs 140 to 148" in section
    for text in ("0.110", "0.229", "0.252", "0.515", "6000", "0.05"):
        assert text in section
    assert "9 volumes" in section and "51 volumes" in section
    assert "chosen before" in section and "validation frames only" in section


def test_wide_section_compares_the_baseline_on_the_same_test_frames():
    section = _wide_section()
    assert "0.105" in section and "0.309" in section  # mean E0, old and new
    assert "F28_005 0.000 0.269" in section.replace("</td><td>", " ")
    assert "6 of 6" in section  # frames the baseline improved on


def test_wide_section_does_not_overclaim_when_the_interval_spans_zero():
    section = _wide_section()
    assert "0.324" in section and "[-0.012, +0.042]" in section
    assert "not distinguishable from no change" in section
    assert "has not been shown to beat doing nothing" in section
    assert "0.491" in section  # the oracle ceiling


def test_wide_section_follows_the_interval_above_and_below_zero():
    above = _wide_section(0.01, 0.05)
    assert "beats doing nothing on these 6 test frames" in above
    assert "not shown to beat" not in above
    below = _wide_section(-0.05, -0.01)
    assert "worse than doing nothing" in below


def test_wide_section_reports_where_the_two_scorings_of_a_frame_differ():
    section = _wide_section()
    assert "F28_005" in section and "0.282" in section and "0.269" in section
    assert "not explained" in section


def test_wide_section_states_the_limits():
    section = _wide_section()
    assert "9 training frames" in section and "memory" in section
    assert "engineering-only" in section and "inferred" in section
    assert "longer than 6000" in section


def test_wide_section_refuses_a_run_that_failed_the_rule():
    with pytest.raises(ValueError, match="rule"):
        _wide_section(proceed=False)


def test_headline_reports_the_wide_segmenter_when_given():
    text = summary.part2_headline(
        0.157, _dw_metrics(-0.042, 0.036), _wide_scorers(), _wide_candidates()
    )
    assert "51" in text and "0.105" in text and "0.309" in text
    assert "0.324" in text and "[-0.012, +0.042]" in text
    assert "not distinguishable from no change" in text
    assert 'href="#part2"' in text


ALL_PQ = {
    "E0": WIDE_PQ["E0"],
    "E2": [0.198, 0.548, 0.357, 0.269, 0.454, 0.012],
    "E4": [0.198, 0.548, 0.347, 0.269, 0.454, 0.012],
    "E5": WIDE_PQ["E5"],
}


def _all_scorers(low=-0.0114, high=0.0, mean=-0.0048):
    run = _wide_scorers(low, high, mean)
    for key, values in ALL_PQ.items():
        run["test"]["methods"][key] = {
            "pq": round(sum(values) / len(values), 6),
            "images": [
                {"image_id": f, "pq": v, "tp": 1}
                for f, v in zip(FRAMES, values, strict=True)
            ],
        }
    return run


def _section_with_all(**kwargs):
    return summary.wide_segmenter_section(
        _wide_candidates(),
        _wide_final(),
        _dw_metrics(-0.042, 0.036),
        _wide_scorers(),
        _all_scorers(**kwargs),
    )


def test_wide_section_reports_the_scorers_trained_on_all_51_frames():
    section = _section_with_all()
    assert "job 165" in section and "all 51 training frames" in section
    assert "0.305" in section and "0.309" in section  # E4 and E0 with 51 frames
    assert "-0.005" in section and "[-0.011, +0.000]" in section
    assert "identical to the unedited baseline on 4 of 6" in section
    assert "did not hold up" in section
    assert "more scorer training data is untested" not in section


def test_wide_section_does_not_claim_the_scorers_accepted_no_edits():
    section = _section_with_all()
    assert "do not record how many edits each scorer accepted" in section


def test_wide_section_without_the_51_frame_run_keeps_the_untested_note():
    section = _wide_section()
    assert "more scorer training data is untested" in section
    assert "job 165" not in section


def test_headline_adds_the_51_frame_scorer_result_when_given():
    text = summary.part2_headline(
        0.157,
        _dw_metrics(-0.042, 0.036),
        _wide_scorers(),
        _wide_candidates(),
        _all_scorers(),
    )
    assert "all 51" in text and "0.305" in text and "no better" in text
    assert "same 2,000 steps" in text and "not proof that more data cannot help" in text


def _diag(accepted, improved, worse, neutral, auroc, by_action):
    return {
        "accepted": accepted,
        "accepted_improved": improved,
        "accepted_worse": worse,
        "accepted_neutral": neutral,
        "ranking": {
            "auroc": auroc,
            "largest_gap_to_keep": 0.147,
            "by_action": {
                a: {"candidates": 40, "truly_better": 10, "auroc": v}
                for a, v in by_action.items()
            },
        },
    }


def _diag_summary(e2, e4):
    oracle = _diag(
        {"delete": 41, "erode": 21, "grow": 29, "split": 2}, 93, 0, 0, 1.0, {}
    )
    return {
        "test": {
            "regions": 132,
            "opportunities": {
                "regions_with_alternatives": 132,
                "regions_with_a_better_candidate": 97,
                "best_action": {"delete": 41, "grow": 29, "erode": 22},
            },
            "methods": {"E2": e2, "E4": e4, "E5": oracle},
        }
    }


DIAG9 = _diag_summary(
    _diag({"delete": 90, "erode": 25}, 37, 34, 44, 0.522, {"delete": 0.44}),
    _diag({"delete": 23}, 17, 3, 3, 0.544, {"delete": 0.71, "erode": 0.20}),
)
DIAG51 = _diag_summary(
    _diag({"grow": 1}, 0, 1, 0, 0.444, {"delete": 0.70}),
    _diag({"grow": 13}, 0, 2, 11, 0.440, {"delete": 0.64, "erode": 0.80}),
)
TRAINING = {"9": (2000, 9), "51": (2000, 51)}


def _section_with_diagnostics():
    return summary.wide_segmenter_section(
        _wide_candidates(),
        _wide_final(),
        _dw_metrics(-0.042, 0.036),
        _wide_scorers(),
        _all_scorers(),
        diagnostics=(DIAG9, DIAG51, TRAINING),
    )


def test_diagnostics_report_what_each_scorer_accepted_and_whether_it_helped():
    section = _section_with_diagnostics()
    for text in ("115", "37", "34", "23", "17", "132 test regions", "97"):
        assert text in section
    assert "93" in section  # the oracle's accepted edits


def test_diagnostics_report_ranking_quality_pooled_and_per_action():
    section = _section_with_diagnostics().replace("</td><td>", " ")
    assert "0.522" in section and "0.440" in section
    assert "within one action type" in section.lower()
    assert "erode 0.80" in section and "delete 0.64" in section
    assert "not tested" in section  # per-action gates are a hypothesis


def test_diagnostics_correct_the_claim_that_more_data_did_not_help():
    section = _section_with_diagnostics()
    assert "222 steps per training volume" in section and "39 steps" in section
    assert "undertrained" in section and "untested" in section
    assert "at the same 2,000 steps" in section.lower()
    assert "More scorer training data did not help here" not in section
    assert "do not record how many edits" not in section


def test_without_diagnostics_the_old_wording_is_unchanged():
    assert "do not record how many edits" in _section_with_all()


def test_diagnostics_leave_out_actions_with_too_few_better_candidates():
    nine = json.loads(json.dumps(DIAG9))
    fifty_one = json.loads(json.dumps(DIAG51))
    ranking = fifty_one["test"]["methods"]["E4"]["ranking"]["by_action"]
    ranking["merge"] = {"candidates": 16, "truly_better": 3, "auroc": 0.67}
    ranking["split"] = {"candidates": 89, "truly_better": 2, "auroc": 0.69}
    section = summary.wide_segmenter_section(
        _wide_candidates(),
        _wide_final(),
        _dw_metrics(-0.042, 0.036),
        _wide_scorers(),
        _all_scorers(),
        diagnostics=(nine, fifty_one, TRAINING),
    )
    assert "merge 0.67" not in section and "split 0.69" not in section
    assert "merge and split are left out" in section.lower()
    assert "fewer than 5" in section


def test_diagnostics_say_the_51_frame_scorers_may_have_been_undertrained():
    section = _section_with_diagnostics()
    assert "may have been undertrained" in section
    assert "probably undertrained" not in section
    assert "abstain margins" in section and "51-frame" in section


def _test_frame_figures(tmp_path: Path) -> Path:
    figures = _figures(tmp_path)
    spec = json.loads((figures / "diff-figure.json").read_text())
    spec.update(
        frame="T1_005",
        shape_zyx=[30, 200, 240],
        full_shape_zyx=[60, 900, 1000],
        crop_zyx=[[10, 40], [100, 300], [200, 440]],
        role="test",
    )
    (figures / "diff-figure.json").write_text(json.dumps(spec))
    return figures


def test_figure_section_describes_a_cropped_test_frame_honestly(tmp_path):
    section = summary.figure_section(_test_frame_figures(tmp_path))
    assert "T1_005" in section and "test frame" in section
    assert "30 by 200 by 240" in section and "60 by 900 by 1,000" in section
    assert "whole frame" in section  # PQ is for the whole frame
    assert "voxel counts" in section and "crop" in section
    assert "exploratory" in section and "not held-out" in section
    assert "development crop" not in section


def test_figure_section_keeps_the_development_wording_without_a_crop(tmp_path):
    section = summary.figure_section(_figures(tmp_path))
    assert "One development crop, H9_002 (not held-out)" in section


def _longer(e4=0.209, low=-0.266, high=0.031, mean=-0.101):
    run = _all_scorers(low, high, mean)
    run["test"]["methods"]["E4"]["pq"] = e4
    return run


def _section_with_longer(**kwargs):
    return summary.wide_segmenter_section(
        _wide_candidates(),
        _wide_final(),
        _dw_metrics(-0.042, 0.036),
        _wide_scorers(),
        _all_scorers(),
        diagnostics=(DIAG9, DIAG51, TRAINING),
        longer=_longer(**kwargs),
    )


def test_longer_training_is_reported_as_tested_not_as_untested():
    section = _section_with_longer()
    assert "11,000 steps" in section and "job 169" in section
    assert "0.209" in section and "[-0.266, +0.031]" in section
    assert "roughly 11,000 steps) is untested" not in section
    assert "did not rescue" in section


def test_longer_training_wording_follows_its_interval():
    worse = _section_with_longer(low=-0.3, high=-0.1, mean=-0.2)
    assert "worse than doing nothing" in worse
    better = _section_with_longer(e4=0.4, low=0.05, high=0.15, mean=0.1)
    assert "beat doing nothing" in better and "did not rescue" not in better
    flat = _section_with_longer()
    assert "not distinguishable from no change" in flat


def test_without_a_longer_run_the_older_wording_is_unchanged():
    section = summary.wide_segmenter_section(
        _wide_candidates(),
        _wide_final(),
        _dw_metrics(-0.042, 0.036),
        _wide_scorers(),
        _all_scorers(),
        diagnostics=(DIAG9, DIAG51, TRAINING),
    )
    assert "roughly 11,000 steps) is untested" in section


def test_headline_reports_the_longer_run_when_there_is_one():
    text = summary.part2_headline(
        0.157,
        _dw_metrics(-0.042, 0.036),
        _wide_scorers(),
        _wide_candidates(),
        _all_scorers(),
        longer=_longer(),
    )
    assert "11,000 steps" in text and "0.209" in text
    assert "not proof that more data cannot help" not in text


def test_figure_section_says_when_the_raw_layer_is_shown_at_reduced_resolution(
    tmp_path,
):
    figures = _test_frame_figures(tmp_path)
    spec = json.loads((figures / "diff-figure.json").read_text())
    spec["raw_display"] = {"display_stride_zyx": [1, 2, 2]}
    (figures / "diff-figure.json").write_text(json.dumps(spec))
    assert "half resolution in x and y" in summary.figure_section(figures)
    (tmp_path / "other").mkdir()
    plain = summary.figure_section(_figures(tmp_path / "other"))
    assert "half resolution" not in plain


def test_figure_section_shows_the_note_about_how_the_frame_was_chosen(tmp_path):
    figures = _test_frame_figures(tmp_path)
    spec = json.loads((figures / "diff-figure.json").read_text())
    spec["note"] = "Chosen as the middle frame <by rule>."
    (figures / "diff-figure.json").write_text(json.dumps(spec))
    section = summary.figure_section(figures)
    assert "Chosen as the middle frame &lt;by rule&gt;." in section
    assert "<by rule>" not in section
