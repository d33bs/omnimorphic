import json

import pytest

from omnimorphic.diagnostics import summarize


def _candidate(name, action, truth, scores, decision):
    return {
        "id": name,
        "action": action,
        "truth_pq": truth,
        "scores": dict.fromkeys(("E1", "E2", "E3", "E4", "E5"), scores),
        "decisions": dict.fromkeys(("E1", "E2", "E3", "E4", "E5"), decision),
    }


def _region(split, region_id, candidates):
    return {
        "split": split,
        "image_id": "img",
        "region_id": region_id,
        "candidates": candidates,
    }


def _records():
    return [
        # Truly better delete, scorer accepts it.
        _region(
            "test",
            "r1",
            [
                _candidate("k1", "keep", 0.2, 0.1, "kept"),
                _candidate("d1", "delete", 0.9, 0.8, "accepted"),
                _candidate("s1", "split", 0.1, 0.0, "lower_score"),
            ],
        ),
        # Truly better grow, scorer prefers keep: a missed opportunity.
        _region(
            "test",
            "r2",
            [
                _candidate("k2", "keep", 0.5, 0.9, "kept"),
                _candidate("g2", "grow", 0.8, 0.2, "lower_score"),
            ],
        ),
        # Worse erode, scorer accepts it: a harmful edit.
        _region(
            "test",
            "r3",
            [
                _candidate("k3", "keep", 0.6, 0.3, "kept"),
                _candidate("e3", "erode", 0.4, 0.7, "accepted"),
            ],
        ),
        # Nothing better exists; scorer abstains inside the margin.
        _region(
            "test",
            "r4",
            [
                _candidate("k4", "keep", 1.0, 0.5, "kept"),
                _candidate("m4", "merge", 0.3, 0.52, "abstained"),
            ],
        ),
        _region(
            "validation",
            "v1",
            [
                _candidate("kv", "keep", 0.5, 0.5, "kept"),
                _candidate("dv", "delete", 0.5, 0.6, "no_change"),
            ],
        ),
    ]


def test_accepted_edits_are_counted_by_action_and_judged_against_the_truth():
    result = summarize(_records())["test"]["methods"]["E4"]
    assert result["accepted"] == {"delete": 1, "erode": 1}
    assert result["accepted_improved"] == 1
    assert result["accepted_worse"] == 1
    assert result["accepted_neutral"] == 0
    assert result["mean_truth_change_of_accepted"] == pytest.approx((0.7 - 0.2) / 2)


def test_each_region_gets_one_outcome_and_they_add_up():
    result = summarize(_records())["test"]
    for method in ("E1", "E2", "E3", "E4", "E5"):
        assert sum(result["methods"][method]["region_outcomes"].values()) == 4
    outcomes = result["methods"]["E4"]["region_outcomes"]
    assert outcomes["accepted"] == 2
    assert result["regions"] == 4


def test_opportunities_count_regions_where_a_better_candidate_exists():
    result = summarize(_records())["test"]
    assert result["opportunities"]["regions_with_a_better_candidate"] == 2
    assert result["opportunities"]["best_action"] == {"delete": 1, "grow": 1}
    assert result["opportunities"]["regions_with_alternatives"] == 4


def test_ranking_quality_uses_the_score_gap_to_keep():
    # Gaps to keep: d1 +0.7 (better), s1 -0.1 (worse), g2 -0.7 (better),
    # e3 +0.4 (worse), m4 +0.02 (worse).
    ranking = summarize(_records())["test"]["methods"]["E4"]["ranking"]
    assert ranking["candidates"] == 5 and ranking["truly_better"] == 2
    assert ranking["scored_above_keep"] == 3
    # d1 (+0.7) outranks all three worse candidates; g2 (-0.7) outranks none.
    assert ranking["auroc"] == pytest.approx(3 / 6)
    assert ranking["largest_gap_to_keep"] == pytest.approx(0.7)


def test_auroc_is_none_when_all_candidates_are_the_same_class():
    records = [
        _region(
            "test",
            "r",
            [
                _candidate("k", "keep", 0.5, 0.5, "kept"),
                _candidate("x", "delete", 0.1, 0.9, "accepted"),
            ],
        )
    ]
    assert summarize(records)["test"]["methods"]["E4"]["ranking"]["auroc"] is None


def test_summary_is_json_safe_and_splits_are_separate():
    result = summarize(_records())
    assert set(result) == {"validation", "test"}
    assert result["validation"]["regions"] == 1
    json.dumps(result, allow_nan=False)


def test_empty_input_is_refused():
    with pytest.raises(ValueError, match="no region"):
        summarize([])


def test_ranking_is_also_reported_per_action_type():
    records = [
        _region(
            "test",
            "a",
            [
                _candidate("k1", "keep", 0.2, 0.1, "kept"),
                _candidate("d1", "delete", 0.9, 0.8, "accepted"),  # better, gap +0.7
                _candidate("g1", "grow", 0.1, 0.5, "accepted"),  # worse, gap +0.4
            ],
        ),
        _region(
            "test",
            "b",
            [
                _candidate("k2", "keep", 0.5, 0.5, "kept"),
                _candidate("d2", "delete", 0.1, 0.4, "lower_score"),  # worse, gap -0.1
                _candidate("g2", "grow", 0.9, 0.6, "accepted"),  # better, gap +0.1
            ],
        ),
    ]
    by_action = summarize(records)["test"]["methods"]["E4"]["ranking"]["by_action"]
    assert by_action["delete"] == {"candidates": 2, "truly_better": 1, "auroc": 1.0}
    assert by_action["grow"] == {"candidates": 2, "truly_better": 1, "auroc": 0.0}


def test_methods_without_scores_in_the_records_are_skipped_and_new_ones_are_summarized():
    records = _records()
    for record in records:
        for candidate in record["candidates"]:
            candidate["scores"]["E6"] = candidate["scores"]["E4"]
            candidate["decisions"]["E6"] = candidate["decisions"]["E4"]
    result = summarize(records)["test"]["methods"]
    assert "E6" in result and result["E6"]["accepted"] == result["E4"]["accepted"]
    assert "E6" not in summarize(_records())["test"]["methods"]
