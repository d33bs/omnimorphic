"""Paired comparisons between methods and between benchmark runs.

Works on the per-specimen PQ that every benchmark report already stores.
"""

import numpy as np

EPSILON = 1e-9


def paired(first: dict, second: dict, seed: int = 0) -> dict:
    """Mean of first - second over shared specimens, with a bootstrap interval."""
    if set(first) != set(second):
        raise ValueError("paired comparison needs the same specimens in both runs")
    ids = sorted(first)
    differences = np.array([first[sid] - second[sid] for sid in ids], dtype=float)
    interval = None
    if len(ids) >= 3:
        draws = (
            np.random.default_rng(seed)
            .choice(differences, size=(1000, len(ids)), replace=True)
            .mean(axis=1)
        )
        interval = [float(x) for x in np.quantile(draws, [0.025, 0.975])]
    return {
        "mean": float(differences.mean()),
        "bootstrap_95_ci": interval,
        "n": len(ids),
        "improved": int((differences > EPSILON).sum()),
        "same": int((np.abs(differences) <= EPSILON).sum()),
        "worse": int((differences < -EPSILON).sum()),
    }


def summarize_runs(runs: dict[str, dict], split: str = "test", seed: int = 0) -> dict:
    """Per run and method: PQ, paired difference to that run's E0, and to the first run."""
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    labels = list(runs)
    first = labels[0]
    summary = {}
    for label in labels:
        methods = runs[label][split]["methods"]
        base = methods["E0"]["specimen_pq"]
        summary[label] = {}
        for name, entry in methods.items():
            row = {"pq": entry["pq"]}
            if name != "E0":
                row["vs_E0"] = paired(entry["specimen_pq"], base, seed)
            if label != first and name in runs[first][split]["methods"]:
                row[f"vs_{first}_same_method"] = paired(
                    entry["specimen_pq"],
                    runs[first][split]["methods"][name]["specimen_pq"],
                    seed,
                )
            summary[label][name] = row
    return summary
