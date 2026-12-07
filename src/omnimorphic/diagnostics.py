"""Summarize per-region benchmark diagnostics: what each method did and why.

The input is the list that ``run_benchmark(..., diagnostics=records)`` fills in.
Every number here is computed from those records; nothing is estimated.
"""

from collections import Counter, defaultdict

from scipy.stats import rankdata

METHODS = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8")
# When several non-keep candidates of one region have different decisions, the
# region is described by the first of these that occurs.
OUTCOME_ORDER = ("accepted", "conflict", "no_change", "abstained", "lower_score")
EPSILON = 1e-9


def _auroc(better: list[bool], gap: list[float]) -> float | None:
    positive = sum(better)
    negative = len(better) - positive
    if not positive or not negative:
        return None
    ranks = rankdata(gap)
    total = sum(r for r, label in zip(ranks, better, strict=True) if label)
    return float((total - positive * (positive + 1) / 2) / (positive * negative))


def _outcome(decisions: list[str | None]) -> str:
    for name in OUTCOME_ORDER:
        if name in decisions:
            return name
    return "lower_score"


def _summarize_split(records: list[dict]) -> dict:
    opportunities = Counter()
    best_action = Counter()
    for record in records:
        keep = record["candidates"][0]
        alternatives = record["candidates"][1:]
        if not alternatives:
            continue
        opportunities["regions_with_alternatives"] += 1
        better = [c for c in alternatives if c["truth_pq"] > keep["truth_pq"] + EPSILON]
        if better:
            opportunities["regions_with_a_better_candidate"] += 1
            best_action[max(better, key=lambda c: c["truth_pq"])["action"]] += 1
    methods = {}
    scored = set(records[0]["candidates"][0]["scores"])
    for method in (m for m in METHODS if m in scored):
        accepted = Counter()
        changes = []
        outcomes = Counter()
        truly, gaps = [], []
        per_action = defaultdict(lambda: ([], []))
        for record in records:
            keep = record["candidates"][0]
            alternatives = record["candidates"][1:]
            if not alternatives:
                continue
            outcomes[_outcome([c["decisions"][method] for c in alternatives])] += 1
            for candidate in alternatives:
                change = candidate["truth_pq"] - keep["truth_pq"]
                truly.append(change > EPSILON)
                gaps.append(candidate["scores"][method] - keep["scores"][method])
                per_action[candidate["action"]][0].append(truly[-1])
                per_action[candidate["action"]][1].append(gaps[-1])
                if candidate["decisions"][method] == "accepted":
                    accepted[candidate["action"]] += 1
                    changes.append(change)
        methods[method] = {
            "accepted": dict(sorted(accepted.items())),
            "accepted_improved": sum(c > EPSILON for c in changes),
            "accepted_worse": sum(c < -EPSILON for c in changes),
            "accepted_neutral": sum(abs(c) <= EPSILON for c in changes),
            "mean_truth_change_of_accepted": (
                sum(changes) / len(changes) if changes else None
            ),
            "region_outcomes": dict(sorted(outcomes.items())),
            "ranking": {
                "candidates": len(gaps),
                "truly_better": sum(truly),
                "scored_above_keep": sum(g > 0 for g in gaps),
                "auroc": _auroc(truly, gaps),
                "largest_gap_to_keep": max(gaps) if gaps else None,
                "by_action": {
                    action: {
                        "candidates": len(flags),
                        "truly_better": sum(flags),
                        "auroc": _auroc(flags, values),
                    }
                    for action, (flags, values) in sorted(per_action.items())
                },
            },
        }
    return {
        "regions": len(records),
        "opportunities": {
            "regions_with_alternatives": opportunities["regions_with_alternatives"],
            "regions_with_a_better_candidate": opportunities[
                "regions_with_a_better_candidate"
            ],
            "best_action": dict(sorted(best_action.items())),
        },
        "methods": methods,
    }


def summarize(records: list[dict]) -> dict:
    """Per split: regions, available improvements, and each method's behaviour."""
    if not records:
        raise ValueError("no region records to summarize")
    by_split = defaultdict(list)
    for record in records:
        by_split[record["split"]].append(record)
    return {split: _summarize_split(rows) for split, rows in sorted(by_split.items())}
