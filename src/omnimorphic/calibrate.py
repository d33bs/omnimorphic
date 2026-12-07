"""Fit one score offset per action type on validation frames only.

Scores from different action types are not on one scale, so a single gate can
reject a whole class of edits that the scorer actually ranks well. An offset is
added to every candidate of one action before ranking and gating. The rule is
fixed here, before any test frame is scored: coordinate search over a small
grid, one action at a time, and an offset is kept only if it raises the
validation score by at least ``MIN_GAIN``. An offset on the edge of the grid is
doubled while validation keeps gaining, up to ``EXTENSION_LIMIT``.
"""

from collections.abc import Callable, Mapping

ACTIONS = ("delete", "grow", "erode", "merge", "split")
BIAS_GRID = (-0.05, 0.0, 0.025, 0.05, 0.1)
MIN_GAIN = 0.01
# If the best offset sits on the edge of the grid, double it while validation
# keeps gaining, but never beyond this magnitude.
EXTENSION_LIMIT = 0.4


def fit_action_biases(
    evaluate: Callable[[Mapping[str, float]], float],
    *,
    grid: tuple[float, ...] = BIAS_GRID,
    min_gain: float = MIN_GAIN,
    actions: tuple[str, ...] = ACTIONS,
) -> dict[str, float]:
    """Return one offset per action; ``evaluate`` scores a full set of offsets."""
    if 0.0 not in grid:
        raise ValueError("the bias grid must include 0.0 (no change)")
    biases = dict.fromkeys(actions, 0.0)
    best = evaluate(biases)
    for action in actions:
        trials = [
            (evaluate({**biases, action: value}), -abs(value), value)
            for value in grid
            if value != 0.0
        ]
        score, _, value = max(trials)
        if score - best >= min_gain:
            edge = max(grid) if value > 0 else min(grid)
            while value == edge and abs(value) * 2 <= EXTENSION_LIMIT:
                wider = value * 2
                wider_score = evaluate({**biases, action: wider})
                if wider_score - score < min_gain:
                    break
                value, score, edge = wider, wider_score, wider
            biases[action] = value
            best = score
    return biases
