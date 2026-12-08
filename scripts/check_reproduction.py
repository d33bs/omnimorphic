"""Check that a rerun of the benchmark reproduced an earlier run's settings and scores."""

import argparse
import json
import math
from pathlib import Path


def mismatches(
    earlier: dict,
    rerun: dict,
    tolerance: float = 1e-9,
    allow_extra: tuple[str, ...] = (),
) -> list[str]:
    """Differences between two runs; ``allow_extra`` names methods only the rerun has."""
    problems = []
    for name in allow_extra:
        if name not in rerun["settings"]:
            problems.append(f"{name} is not in the rerun, so it cannot be an extra")
    kept = {k: v for k, v in rerun["settings"].items() if k not in allow_extra}
    if earlier["settings"] != kept:
        problems.append(f"settings differ: {earlier['settings']} vs {kept}")
    for role in ("validation", "test"):
        for method, entry in earlier[role]["methods"].items():
            other = rerun[role]["methods"][method]
            if not math.isclose(entry["pq"], other["pq"], abs_tol=tolerance):
                problems.append(f"{role} {method}: {entry['pq']} vs {other['pq']}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earlier", type=Path, required=True)
    parser.add_argument("--rerun", type=Path, required=True)
    parser.add_argument(
        "--allow-extra",
        action="append",
        default=[],
        help="a method the rerun adds on purpose; everything else must still match",
    )
    args = parser.parse_args()
    problems = mismatches(
        json.loads(args.earlier.read_text()),
        json.loads(args.rerun.read_text()),
        allow_extra=tuple(args.allow_extra),
    )
    if problems:
        parser.exit(1, "Not reproduced:\n" + "\n".join(problems) + "\n")
    print("reproduced settings and every method's mean PQ on validation and test")


if __name__ == "__main__":
    main()
