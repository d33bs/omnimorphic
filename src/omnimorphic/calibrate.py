"""Fit one score offset per action type on validation frames only.

Scores from different action types are not on one scale, so a single gate can
reject a whole class of edits that the scorer actually ranks well. An offset is
added to every candidate of one action before ranking and gating. The rule is
fixed here, before any test frame is scored: coordinate search over a small
grid, one action at a time, and an offset is kept only if it raises the
validation score by at least ``MIN_GAIN``. An offset on the edge of the grid is
doubled while validation keeps gaining, up to ``EXTENSION_LIMIT``.
"""

import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path

from .render import AnalyticRenderer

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


def validate_action_bias(bias: Mapping[str, float] | None) -> dict[str, float]:
    """Check an offsets mapping and return a plain dict copy."""
    if bias is None:
        return {}
    if not isinstance(bias, Mapping):
        raise ValueError("action_bias must be a mapping from action to offset")
    checked = {}
    for action, value in bias.items():
        if action == "keep" or not isinstance(action, str):
            raise ValueError("action_bias cannot shift keep and needs named actions")
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError("action_bias offsets must be finite numbers")
        checked[action] = float(value)
    return checked


def load_calibration(path: Path, method: str | None = None) -> dict:
    """Read gate settings and offsets fitted on validation frames.

    ``path`` is either a plain settings object, or a benchmark report, in which
    case ``method`` names which method's fitted settings to use.
    """
    document = json.loads(Path(path).read_text())
    if isinstance(document, dict) and "settings" in document:
        if method is None:
            raise ValueError("a benchmark report needs --calibration-method")
        if method not in document["settings"]:
            raise ValueError(f"report has no settings for {method}")
        document = document["settings"][method]
    if not isinstance(document, dict):
        raise ValueError("calibration must be a JSON object")
    for key in ("threshold", "ambiguity_margin"):
        value = document.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"calibration needs a numeric {key}")
    return {
        "threshold": float(document["threshold"]),
        "ambiguity_margin": float(document["ambiguity_margin"]),
        "action_bias": validate_action_bias(document.get("action_bias", {})),
    }


def load_fitted_renderer(document: dict) -> AnalyticRenderer:
    """Restore the analytic renderer from a benchmark report without fitting."""
    renderer = document.get("analytic_renderer")
    if not isinstance(renderer, dict) or renderer.get("fit_split") != "train":
        raise ValueError("frozen renderer must be fitted on training data")
    data: dict[str, float] = {}
    for name in ("background", "foreground", "sigma_um"):
        value = renderer.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or not (value > 0 if name == "sigma_um" else 0 <= value <= 1)
        ):
            raise ValueError(f"invalid frozen renderer {name}")
        data[name] = float(value)
    return AnalyticRenderer(**data)
