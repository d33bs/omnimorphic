import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "build_interim_summary", ROOT / "scripts/build_interim_summary.py"
)
summary = importlib.util.module_from_spec(spec)
sys.modules["build_interim_summary"] = summary
spec.loader.exec_module(summary)

SPECIMENS = ("a", "b", "c", "d", "e", "f")
ALL = ("E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8")


def _methods(per_method):
    out = {}
    for name in ALL:
        values = per_method.get(name, per_method["E0"])
        out[name] = {
            "pq": sum(values) / len(values),
            "specimen_pq": dict(zip(SPECIMENS, values, strict=False)),
            "images": [
                {"image_id": f"F{i}", "specimen_id": sid, "pq": v}
                for i, (sid, v) in enumerate(zip(SPECIMENS, values, strict=False))
            ],
        }
    return out


def _report(test, validation, settings):
    return {
        "settings": settings,
        "validation": {"methods": _methods(validation)},
        "test": {"methods": _methods(test)},
    }


def _gates(bias=None):
    return {
        m: {
            "threshold": 0.0,
            "ambiguity_margin": 0.05,
            **({"action_bias": bias[m]} if bias and m in bias else {}),
        }
        for m in ALL[1:]
    }


BASE = [0.3, 0.3, 0.3, 0.3, 0.3, 0.3]
UP = [0.4, 0.35, 0.3, 0.4, 0.35, 0.38]
DOWN = [0.2, 0.25, 0.3, 0.2, 0.25, 0.22]
ZERO = dict.fromkeys(("delete", "grow", "erode", "merge", "split"), 0.0)


def _run(e3_cal=UP, e8_cal=UP, e4_cal=BASE, e7_cal=UP, e6_cal=None):
    uncal = _report(
        {"E0": BASE, "E5": [0.5] * 6}, {"E0": [0.4] * 3, "E5": [0.6] * 3}, _gates()
    )
    cal = _report(
        {
            "E0": BASE,
            "E3": e3_cal,
            "E7": e7_cal,
            "E8": e8_cal,
            "E4": e4_cal,
            "E5": [0.5] * 6,
            **({"E6": e6_cal} if e6_cal else {}),
        },
        {"E0": [0.4] * 3, "E3": [0.45] * 3, "E5": [0.6] * 3},
        _gates(
            {
                "E3": {**ZERO, "delete": 0.2},
                "E7": {**ZERO, "delete": 0.1},
                "E8": {**ZERO, "delete": 0.1, "erode": -0.05},
                "E4": ZERO,
            }
        ),
    )
    renderer = {
        "validation": {
            "learned_l1": 0.13,
            "analytic_l1": 0.16,
            "crops": 9,
            "volumes": 3,
        },
        "test": {
            "learned_l1": 0.16,
            "analytic_l1": 0.2,
            "crops": 18,
            "volumes": 6,
            "exploratory": True,
        },
        "decision": {"keep_learned_renderer": True},
    }
    return {"uncal": uncal, "cal": cal, "renderer": renderer}


def _record(method_gain):
    candidates = [
        {
            "id": "r1:keep",
            "action": "keep",
            "truth_pq": 0.2,
            "scores": dict.fromkeys(ALL[1:], 0.0),
            "decisions": dict.fromkeys(ALL[1:], "kept"),
        },
        {
            "id": "r1:delete",
            "action": "delete",
            "truth_pq": 0.9,
            "scores": dict.fromkeys(ALL[1:], method_gain),
            "decisions": dict.fromkeys(ALL[1:], "accepted"),
        },
        {
            "id": "r1:erode",
            "action": "erode",
            "truth_pq": 0.1,
            "scores": dict.fromkeys(ALL[1:], -0.1),
            "decisions": dict.fromkeys(ALL[1:], "lower_score"),
        },
    ]
    return {
        "split": "test",
        "image_id": "a",
        "region_id": "r1",
        "candidates": candidates,
    }


def _section(part2=None, **kwargs):
    runs = {"w9": _run(**kwargs), "w51": _run(**kwargs)}
    records = {k: [_record(0.3)] for k in runs}
    return summary.calibration_section(runs, records, part2), runs, records


def test_the_section_reports_pq_before_and_after_calibration_per_method():
    section, *_ = _section()
    for text in ("E3", "E7", "E8", "E4", "E5", "0.300", "0.363", "+0.063"):
        assert text in section


def test_fitted_offsets_are_listed_and_zero_offsets_are_omitted():
    section, *_ = _section()
    assert "delete +0.2" in section and "erode -0.05" in section
    assert "grow +0" not in section and "merge +0" not in section


def test_wording_follows_the_paired_interval_for_the_key_comparison():
    better, *_ = _section()
    assert "above zero" in better
    worse, *_ = _section(e3_cal=DOWN, e7_cal=DOWN, e8_cal=DOWN)
    assert "below zero" in worse
    flat, *_ = _section(e3_cal=BASE, e7_cal=BASE, e8_cal=BASE)
    assert "includes zero" in flat or "no change" in flat


def test_learned_renderer_is_compared_with_the_analytic_renderer_not_assumed_better():
    section, *_ = _section(e8_cal=UP, e7_cal=UP)
    assert "learned renderer" in section and "analytic" in section
    assert "0.130" in section and "0.160" in section  # the reconstruction check
    assert "not distinguishable" in section or "no better" in section


def test_accepted_edits_come_from_the_records_and_say_who_improved():
    section, *_ = _section()
    assert "delete" in section and "improved" in section
    assert "oracle" in section.lower()


def test_test_numbers_are_labelled_exploratory_and_validation_size_is_stated():
    section, *_ = _section()
    assert "exploratory" in section and "3 validation frames" in section


def test_methods_that_do_not_depend_on_learned_weights_must_agree_across_runs():
    runs = {"w9": _run(), "w51": _run(e3_cal=DOWN)}
    with pytest.raises(ValueError, match="E3"):
        summary.calibration_section(runs, {k: [_record(0.3)] for k in runs})


def test_the_section_is_static_text_with_no_script():
    section, *_ = _section()
    assert "<script" not in section


OLD = {"test": {"methods": {"E0": {"pq": 0.105}}}}
WIDE = {"test": {"methods": {"E0": {"pq": 0.309}, "E5": {"pq": 0.491}}}}


def _part2(e4=(0.324, 0.305, 0.209), e2=(0.130, 0.306, 0.225)):
    # The interval sits 0.25 to 0.35 below the score, so a score of 0.5 gives an
    # interval above zero and a score near 0.3 gives one that includes zero.
    out = {}
    for key, v4, v2 in zip(("w9", "w51", "w11k"), e4, e2, strict=True):
        out[key] = {
            "test": {
                "methods": {
                    "E0": {"pq": 0.309},
                    "E2": {"pq": v2},
                    "E4": {"pq": v4},
                },
                "paired": {
                    "E4_minus_E0": {
                        "mean": v4 - 0.309,
                        "bootstrap_95_ci": [v4 - 0.35, v4 - 0.25],
                    }
                },
            }
        }
    return out


def _story(part2=None, **kwargs):
    runs = {"w9": _run(**kwargs), "w51": _run(**kwargs), "w11k": _run(**kwargs)}
    records = {k: [_record(0.3)] for k in runs}
    return summary.story_so_far(OLD, WIDE, part2 or _part2(), runs, records)


def test_story_gives_the_numbers_in_the_order_of_the_argument():
    text = _story()
    positions = [
        text.index(t) for t in ("0.105", "0.309", "0.491", "scorers", "calibrat")
    ]
    assert positions == sorted(positions)
    assert "6 test frames" in text or "six test frames" in text


def test_story_says_the_learned_scorers_did_not_beat_doing_nothing_when_so():
    text = _story(e4_cal=BASE)
    assert "did not beat" in text and "more training" in text


def test_story_does_not_say_scorers_failed_when_one_beats_the_baseline():
    text = _story(part2=_part2(e4=(0.5, 0.305, 0.209)))
    assert "did not beat" not in text
    assert "beat" in text


def test_story_reports_calibrated_evidence_and_what_it_accepted():
    text = _story()
    assert "0.363" in text and "+0.063" in text
    assert "delete" in text and "improved" in text


def test_story_is_exploratory_and_names_the_open_limits():
    text = _story()
    assert "exploratory" in text and "provisional" in text
    # The story defers its caveats to the section below the figures.
    assert "caveats sit below the figures" in text


def test_story_quotes_the_part_two_scorer_numbers_so_the_page_agrees_with_itself():
    text = _story()
    assert "0.324" in text and "0.305" in text and "0.209" in text
    assert "0.203" not in text


def test_learned_renderer_comparisons_are_collapsed_and_cover_both_statistics():
    section, *_ = _section()
    assert section.count("learned renderer's change-local evidence") == 1
    assert "whole-patch residual (E6)" in section
    assert "in all 2 scorer runs" in section


def test_differences_from_part_two_gates_are_stated_with_their_size():
    section, *_ = _section(part2=_part2(e2=(0.100, 0.100, 0.100)))
    assert "chosen on 3 validation frames here and on 1 in Part 2" in section
    assert "largest difference is 0.200" in section
    assert "E2" in section


def test_no_part_two_note_without_part_two_numbers():
    section, *_ = _section()
    assert "largest difference" not in section


def test_a_per_frame_table_shows_where_the_gain_comes_from():
    section, *_ = _section()
    assert "Per frame" in section
    assert "F0" in section and "F5" in section
    assert "largest single-frame gain" in section


def test_the_per_frame_sentence_names_the_dominant_frame():
    skewed = [0.9, 0.3, 0.3, 0.3, 0.3, 0.3]
    section, *_ = _section(e3_cal=skewed)
    assert "F0" in section and "+0.600" in section


def test_when_scorer_runs_disagree_each_run_is_named_with_its_own_reading():
    runs = {"w9": _run(e6_cal=UP), "w51": _run(e6_cal=DOWN)}
    records = {k: [_record(0.3)] for k in runs}
    section = summary.calibration_section(runs, records)
    sentence = section[section.index("whole-patch residual (E6)") :]
    sentence = sentence[: sentence.index("</p>")]
    assert "scorers trained on 9 frames" in sentence
    assert "scorers trained on 51 frames" in sentence
    assert "was not distinguishable from" in sentence and "was worse than" in sentence
    assert "intervals disagree" not in sentence


def test_story_says_what_the_learned_renderer_did_against_the_analytic_one():
    # The story keeps only the headline: learned scoring did not beat doing
    # nothing. The per-run learned-renderer verdicts live in Part 3's section
    # (tested separately), so the numeric E6/E8 soup stays out of the intro.
    with_up = _story(e6_cal=UP)
    assert "did not beat doing nothing" in with_up
    assert "0.900" not in with_up
    with_down = _story(e6_cal=DOWN)
    assert "did not beat doing nothing" in with_down
    assert "0.001" not in with_down


def test_scorer_bullets_say_on_how_many_frames_a_scorer_was_worse():
    section, *_ = _section(e4_cal=DOWN)
    assert "better on 0 frames, the same on 1 frame, worse on 5 frames" in section
