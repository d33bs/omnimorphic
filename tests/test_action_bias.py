"""Per-action score offsets: cross-action calibration, fitted on validation only."""

import numpy as np
import pytest

from omnimorphic.calibrate import ACTIONS, BIAS_GRID, MIN_GAIN, fit_action_biases
from omnimorphic.candidates import generate_candidates
from omnimorphic.metrics import instance_metrics
from omnimorphic.refine import select_candidates


def _delete_case():
    truth = np.zeros((3, 3, 12), dtype=np.uint32)
    truth[0:3, 0:3, 1:4] = 1
    labels = truth.copy()
    labels[0:3, 0:3, 7:10] = 2  # false positive: deleting it is the right edit
    regions = generate_candidates(labels, (1.0, 1.0, 1.0))
    scores = {}
    for region in regions:
        keep = instance_metrics(truth[region.roi], region.candidates[0].labels)["pq"]
        for candidate in region.candidates:
            pq = instance_metrics(truth[region.roi], candidate.labels)["pq"]
            # A scorer that ranks correctly but sits below keep for every edit:
            # a truly better edit lands at -0.01, a truly worse one at -0.09.
            scores[candidate.hypothesis_id] = (
                pq if candidate.action == "keep" else keep + 0.04 * (pq - keep) - 0.05
            )
    return truth, labels, regions, scores


def test_without_a_bias_the_selection_is_unchanged():
    _, labels, regions, scores = _delete_case()
    plain = select_candidates(
        labels, regions, scores, threshold=0.0, ambiguity_margin=0.0
    )
    empty = select_candidates(
        labels, regions, scores, threshold=0.0, ambiguity_margin=0.0, action_bias={}
    )
    np.testing.assert_array_equal(plain.labels, empty.labels)
    assert plain.decisions == empty.decisions


def test_a_bias_can_lift_a_correct_but_offset_action_over_the_gate():
    truth, labels, regions, scores = _delete_case()
    plain = select_candidates(
        labels, regions, scores, threshold=0.0, ambiguity_margin=0.0
    )
    assert plain.decisions.get("r2:delete") != "accepted"
    lifted = select_candidates(
        labels,
        regions,
        scores,
        threshold=0.0,
        ambiguity_margin=0.0,
        action_bias={"delete": 0.05},
    )
    assert lifted.decisions["r2:delete"] == "accepted"
    assert (
        instance_metrics(truth, lifted.labels)["pq"]
        > instance_metrics(truth, labels)["pq"]
    )


def test_a_bias_only_moves_its_own_action():
    _, labels, regions, scores = _delete_case()
    other = select_candidates(
        labels,
        regions,
        scores,
        threshold=0.0,
        ambiguity_margin=0.0,
        action_bias={"grow": 0.05, "erode": 0.05},
    )
    assert other.decisions.get("r2:delete") != "accepted"


def test_the_keep_option_cannot_be_biased_and_values_must_be_finite():
    _, labels, regions, scores = _delete_case()
    for bad in ({"keep": 0.1}, {"delete": float("nan")}, {"delete": float("inf")}):
        with pytest.raises(ValueError, match="action_bias"):
            select_candidates(
                labels,
                regions,
                scores,
                threshold=0.0,
                ambiguity_margin=0.0,
                action_bias=bad,
            )


def test_the_grid_includes_no_change_and_the_rule_is_fixed_in_advance():
    assert 0.0 in BIAS_GRID
    assert MIN_GAIN == 0.01
    assert ACTIONS == ("delete", "grow", "erode", "merge", "split")


def _evaluator(gains):
    """Validation score as a function of the biases: a table of per-action gains."""

    def evaluate(biases):
        return 0.5 + sum(gains.get(a, {}).get(v, 0.0) for a, v in biases.items())

    return evaluate


def test_fit_keeps_zero_unless_the_gain_clears_the_fixed_margin():
    gains = {"delete": {0.05: 0.02}, "grow": {0.05: 0.005}}
    assert fit_action_biases(_evaluator(gains)) == {
        "delete": 0.05,
        "grow": 0.0,
        "erode": 0.0,
        "merge": 0.0,
        "split": 0.0,
    }


def test_fit_prefers_the_smaller_bias_when_gains_tie():
    gains = {"delete": {0.025: 0.03, 0.05: 0.03, 0.1: 0.03}}
    assert fit_action_biases(_evaluator(gains))["delete"] == 0.025


def test_fit_considers_negative_biases_and_every_action():
    gains = {"erode": {-0.05: 0.04}, "split": {0.1: 0.02}}
    fitted = fit_action_biases(_evaluator(gains))
    assert fitted["erode"] == -0.05 and fitted["split"] == 0.1
    assert set(fitted) == set(ACTIONS)


def test_fit_evaluates_each_candidate_bias_once_and_stays_bounded():
    calls = []

    def evaluate(biases):
        calls.append(dict(biases))
        return 0.5

    fit_action_biases(evaluate)
    assert len(calls) == 1 + len(ACTIONS) * (len(BIAS_GRID) - 1)


def test_fit_extends_the_grid_while_the_optimum_sits_on_its_edge_and_still_gains():
    gains = {"delete": {0.1: 0.02, 0.2: 0.04, 0.4: 0.041}}
    assert fit_action_biases(_evaluator(gains))["delete"] == 0.2


def test_fit_extension_is_capped_and_works_on_the_negative_edge():
    rising = {"delete": {0.1: 0.02, 0.2: 0.04, 0.4: 0.06, 0.8: 0.08}}
    assert fit_action_biases(_evaluator(rising))["delete"] == 0.4
    falling = {"erode": {-0.05: 0.02, -0.1: 0.04, -0.2: 0.045}}
    assert fit_action_biases(_evaluator(falling))["erode"] == -0.1


def test_fit_does_not_extend_when_the_optimum_is_inside_the_grid():
    calls = []

    def evaluate(biases):
        calls.append(dict(biases))
        return 0.5 + (0.05 if biases["delete"] == 0.05 else 0.0)

    assert fit_action_biases(evaluate)["delete"] == 0.05
    assert all(abs(c["delete"]) <= 0.1 for c in calls)
