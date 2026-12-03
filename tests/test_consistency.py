import json

import numpy as np
import pytest

from omnimorphic.candidates import generate_candidates
from omnimorphic.consistency import Frame, Record, analyze, score_frame, summarize
from omnimorphic.metrics import instance_metrics
from omnimorphic.render import AnalyticRenderer


def _region(frame, rid, keep_pq, keep_score, edits):
    """Records for one region. edits: (action, hypothesis suffix, score, true pq)."""
    rows = [Record(frame, rid, f"{rid}:keep", "keep", keep_score, keep_pq)]
    rows += [
        Record(frame, rid, f"{rid}:{suffix}", action, score, pq)
        for action, suffix, score, pq in edits
    ]
    return rows


def test_top_scored_edit_is_counted_as_beating_tying_or_losing_keep():
    records = []
    # delete scored best and truly better than keep
    records += _region("f", "r1", 0.5, -0.30, [("delete", "delete", -0.10, 0.9)])
    # delete scored best but truly worse
    records += _region("f", "r2", 0.8, -0.30, [("delete", "delete", -0.10, 0.4)])
    # delete scored best, within the tolerance of keep: not informative for delete
    records += _region(
        "f",
        "r3",
        0.8,
        -0.30,
        [("delete", "delete", -0.10, 0.805), ("erode", "erode", -0.5, 0.2)],
    )
    out = summarize(records, tolerance=0.01, min_informative=1)["by_action"]["delete"]
    assert (out["beats"], out["ties"], out["loses"]) == (1, 0, 1)
    assert out["edit_chosen"] == 2 and out["informative"] == 2


def test_regions_where_the_type_cannot_change_the_outcome_are_not_informative():
    records = _region("f", "r1", 0.8, -0.3, [("delete", "delete", -0.1, 0.805)])
    out = summarize(records, tolerance=0.01, min_informative=1)["by_action"]["delete"]
    assert out["regions"] == 1 and out["informative"] == 0
    assert out["beats"] == out["ties"] == out["loses"] == 0


def test_each_edit_type_is_judged_against_keep_alone_not_against_other_types():
    # The best-scored option overall is delete, but for erode the question is
    # only "erode or keep".
    records = _region(
        "f",
        "r1",
        0.5,
        -0.30,
        [("delete", "delete", -0.05, 0.9), ("erode", "erode", -0.10, 0.9)],
    )
    by = summarize(records, tolerance=0.01, min_informative=1)["by_action"]
    assert by["erode"]["beats"] == 1 and by["delete"]["beats"] == 1


def test_keeping_is_reported_and_a_missed_gain_is_counted():
    records = _region("f", "r1", 0.5, -0.05, [("delete", "delete", -0.30, 0.9)])
    out = summarize(records, tolerance=0.01, min_informative=1)["by_action"]["delete"]
    assert out["edit_chosen"] == 0 and out["kept"] == 1 and out["missed"] == 1


def test_grow_picks_the_best_scored_of_its_axis_variants():
    records = _region(
        "f",
        "r1",
        0.5,
        -0.30,
        [
            ("grow", "grow-z", -0.20, 0.4),
            ("grow", "grow-y", -0.10, 0.9),
            ("grow", "grow-x", -0.25, 0.4),
        ],
    )
    out = summarize(records, tolerance=0.01, min_informative=1)["by_action"]["grow"]
    assert out["beats"] == 1 and out["loses"] == 0


def test_chance_rates_say_how_often_a_random_edit_would_help_or_hurt():
    records = _region("f", "r1", 0.5, -0.3, [("delete", "delete", -0.1, 0.9)])
    records += _region("f", "r2", 0.8, -0.3, [("delete", "delete", -0.1, 0.4)])
    records += _region("f", "r3", 0.8, -0.3, [("delete", "delete", -0.1, 0.4)])
    out = summarize(records, tolerance=0.01, min_informative=1)["by_action"]["delete"]
    assert out["chance_beats"] == pytest.approx(1 / 3)
    assert out["chance_loses"] == pytest.approx(2 / 3)


def _many(n_good, n_bad):
    records = []
    for i in range(n_good):
        records += _region("f", f"g{i}", 0.5, -0.3, [("delete", "delete", -0.1, 0.9)])
    for i in range(n_bad):
        records += _region("f", f"b{i}", 0.8, -0.3, [("delete", "delete", -0.1, 0.4)])
    return records


def test_status_needs_ten_informative_regions_and_more_wins_than_losses():
    def status(records):
        return summarize(records)["by_action"]["delete"]["status"]

    assert status(_many(9, 0)) == "underpowered"  # all wins, but only 9 regions
    assert status(_many(8, 4)) == "signal"
    assert status(_many(4, 8)) == "no_signal"
    assert status(_many(6, 6)) == "no_signal"  # a tie is not signal


def test_tolerance_sets_what_counts_as_a_tie():
    records = _region("f", "r1", 0.50, -0.3, [("delete", "delete", -0.1, 0.505)])
    strict = summarize(records, tolerance=0.001, min_informative=1)["by_action"]
    loose = summarize(records, tolerance=0.01, min_informative=1)["by_action"]
    assert strict["delete"]["beats"] == 1
    assert loose["delete"]["ties"] == 0 and loose["delete"]["informative"] == 0
    assert np.isfinite(strict["delete"]["chance_beats"])


def _ranked(rid, scores, truths):
    names = ["keep", "delete", "erode", "grow"]
    actions = names
    return [
        Record("f", rid, f"{rid}:{n}", a, s, t)
        for n, a, s, t in zip(names, actions, scores, truths, strict=True)
    ]


def test_rank_correlation_is_one_when_scores_order_candidates_like_truth():
    records = _ranked("r1", [0.1, 0.2, 0.3, 0.4], [0.1, 0.5, 0.6, 0.9])
    out = summarize(records)["rank_correlation"]
    assert out["regions"] == 1 and out["mean"] == pytest.approx(1.0)


def test_rank_correlation_is_minus_one_when_scores_reverse_the_truth():
    records = _ranked("r1", [0.4, 0.3, 0.2, 0.1], [0.1, 0.5, 0.6, 0.9])
    assert summarize(records)["rank_correlation"]["mean"] == pytest.approx(-1.0)


def test_rank_correlation_skips_regions_where_truth_or_score_is_constant():
    flat_truth = _ranked("r1", [0.1, 0.2, 0.3, 0.4], [0.5, 0.5, 0.5, 0.5])
    flat_score = _ranked("r2", [0.2, 0.2, 0.2, 0.2], [0.1, 0.5, 0.6, 0.9])
    out = summarize(flat_truth + flat_score)["rank_correlation"]
    assert out["regions"] == 0 and out["mean"] is None and out["median"] is None


def test_rank_correlation_reports_mean_and_median_over_regions():
    records = _ranked("r1", [0.1, 0.2, 0.3, 0.4], [0.1, 0.5, 0.6, 0.9])
    records += _ranked("r2", [0.4, 0.3, 0.2, 0.1], [0.1, 0.5, 0.6, 0.9])
    records += _ranked("r3", [0.1, 0.2, 0.3, 0.4], [0.1, 0.5, 0.6, 0.9])
    out = summarize(records)["rank_correlation"]
    assert out["regions"] == 3
    assert out["median"] == pytest.approx(1.0)
    assert out["mean"] == pytest.approx(1 / 3)


SPACING = (1.0, 1.0, 1.0)


def _two_blobs():
    """Reference with two touching blobs, a baseline that merges them, and an
    image rendered from the reference."""
    grid = np.indices((24, 24, 40)).astype(float)
    centers = ((12.0, 12.0, 14.0), (12.0, 12.0, 26.0))
    distance = [np.sqrt(sum((grid[i] - c[i]) ** 2 for i in range(3))) for c in centers]
    inside = (distance[0] <= 7) | (distance[1] <= 7)
    reference = np.where(distance[0] <= distance[1], 1, 2) * inside
    baseline = inside.astype(np.uint32)
    image = AnalyticRenderer()(reference, SPACING)
    return reference.astype(np.uint32), baseline, image


def test_score_frame_returns_one_record_per_candidate_with_score_and_true_pq():
    reference, baseline, image = _two_blobs()
    renderer = AnalyticRenderer()
    records = score_frame("blobs", baseline, reference, image, SPACING, renderer)
    regions = generate_candidates(baseline, SPACING)
    expected = {c.hypothesis_id for r in regions for c in r.candidates}
    assert {r.hypothesis_id for r in records} == expected
    assert len(records) == len(expected) and {r.frame for r in records} == {"blobs"}
    region = regions[0]
    for candidate in region.candidates:
        record = next(r for r in records if r.hypothesis_id == candidate.hypothesis_id)
        residual = np.mean(
            np.abs(renderer(candidate.labels, SPACING) - image[region.roi])
        )
        assert record.score == pytest.approx(-residual)
        truth = instance_metrics(reference[region.roi], candidate.labels)["pq"]
        assert record.true_pq == pytest.approx(truth)


def test_a_consistent_image_ranks_the_true_split_above_keeping_the_merged_blob():
    reference, baseline, image = _two_blobs()
    records = score_frame(
        "blobs", baseline, reference, image, SPACING, AnalyticRenderer()
    )
    keep = next(r for r in records if r.action == "keep")
    split = next(r for r in records if r.action == "split")
    assert split.true_pq > keep.true_pq
    assert split.score > keep.score


def test_gains_compare_the_scorer_with_the_best_possible_and_a_random_pick():
    records = _region("f", "r1", 0.5, -0.3, [("delete", "delete", -0.1, 0.9)])
    records += _region("f", "r2", 0.8, -0.3, [("delete", "delete", -0.1, 0.4)])
    out = summarize(records, tolerance=0.01, min_informative=1)["by_action"]["delete"]
    assert out["mean_gain"] == pytest.approx(0.0)  # +0.4 and -0.4
    assert out["oracle_gain"] == pytest.approx(0.2)  # best: +0.4 and keep (0)
    assert out["chance_gain"] == pytest.approx(0.0)  # a random pick gives the same


def test_keeping_contributes_no_gain_and_correct_keeps_are_counted():
    # The scorer keeps in both regions. In r1 an edit would have helped.
    records = _region("f", "r1", 0.5, -0.05, [("delete", "delete", -0.3, 0.9)])
    records += _region("f", "r2", 0.8, -0.05, [("delete", "delete", -0.3, 0.4)])
    out = summarize(records, tolerance=0.01, min_informative=1)["by_action"]["delete"]
    assert out["mean_gain"] == pytest.approx(0.0)
    assert out["missed"] == 1 and out["correct_keeps"] == 1
    assert out["oracle_gain"] == pytest.approx(0.2)


def test_signal_is_flagged_when_even_a_random_edit_would_pass_the_rule():
    # Every edit helps, as when baseline masks are too small, so random picks win.
    always_helps = []
    for i in range(12):
        always_helps += _region(
            "f", f"r{i}", 0.5, -0.3, [("grow", "grow-z", -0.1, 0.9)]
        )
    out = summarize(always_helps)["by_action"]["grow"]
    assert out["status"] == "signal" and out["random_would_pass"] is True
    mostly_harmful = _many(4, 8)  # a random delete would lose more often than win
    assert (
        summarize(mostly_harmful)["by_action"]["delete"]["random_would_pass"] is False
    )


def test_gains_are_none_when_there_is_nothing_to_judge():
    records = _region("f", "r1", 0.8, -0.3, [("delete", "delete", -0.1, 0.805)])
    out = summarize(records, min_informative=1)["by_action"]["delete"]
    assert out["mean_gain"] is None and out["oracle_gain"] is None
    assert out["chance_gain"] is None and out["random_would_pass"] is None


def _frame(frame_id, group, reference_shift=0):
    reference, baseline, image = _two_blobs()
    return Frame(
        frame_id=frame_id,
        group=group,
        image=image,
        baseline=baseline,
        reference=reference,
        spacing=SPACING,
        baseline_source="test",
    )


def test_analyze_summarizes_by_renderer_tolerance_and_group():
    frames = iter([_frame("a", "development"), _frame("b", "later_stage")])
    out = analyze(frames, tolerances=(0.01, 0.001), min_informative=1)
    assert [f["frame"] for f in out["frames"]] == ["a", "b"]
    assert out["frames"][0]["reference_nuclei"] == 2
    assert out["frames"][0]["baseline_objects"] == 1
    assert set(out["renderers"]) == {"default", "fit_to_baseline"}
    summaries = out["renderers"]["default"]["summaries"]
    assert set(summaries) == {"0.01", "0.001"}
    assert set(summaries["0.01"]) == {"all", "development", "later_stage"}
    one = summaries["0.01"]["development"]["regions"]
    assert summaries["0.01"]["all"]["regions"] == 2 * one
    json.dumps(out, allow_nan=False)  # fully serializable, no NaN


def test_fitted_renderer_learns_intensities_from_the_baseline_not_the_reference():
    frame = _frame("a", "development")
    out = analyze(iter([frame]), tolerances=(0.01,), min_informative=1)
    fitted = out["renderers"]["fit_to_baseline"]["fitted"]["a"]
    inside = frame.baseline > 0
    assert fitted["foreground"] == pytest.approx(float(frame.image[inside].mean()))
    assert fitted["background"] == pytest.approx(float(frame.image[~inside].mean()))
    default = out["renderers"]["default"]["settings"]
    assert default["foreground"] == 1.0 and default["background"] == 0.0


def test_analyze_keeps_no_filesystem_paths_in_its_output():
    out = analyze(iter([_frame("a", "development")]), tolerances=(0.01,))
    text = json.dumps(out)
    assert "/Users/" not in text and "/mnt/" not in text
