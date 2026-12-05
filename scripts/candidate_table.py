"""Compare U-Net training settings on validation frames and apply a fixed rule.

Each candidate is a ``pilot`` output directory scored on the same validation
frames. The rule is fixed before any result exists: the best setting (highest
mean validation PQ, ties to fewer steps) must beat the reference setting by at
least ``--margin`` mean PQ, otherwise the work stops. The reference is never
chosen as the best.
"""

import argparse
import json
from pathlib import Path


def _load(directory: Path) -> dict:
    frames = json.loads((directory / "metrics.json").read_text())["frames"]
    pqs = {f["frame"]: f["baseline"]["pq"] for f in frames}
    return {
        "frames": sorted(pqs),
        "mean_pq": sum(pqs.values()) / len(pqs),
        "per_frame": pqs,
        "mean_oracle_pq": sum(f["oracle"]["pq"] for f in frames) / len(frames),
        "objects": {f["frame"]: f["baseline"]["objects"] for f in frames},
    }


def compare(
    candidates: dict[str, tuple[Path, int]], reference: str, margin: float
) -> dict:
    if reference not in candidates:
        raise ValueError(f"reference {reference!r} is not among the candidates")
    loaded = {label: _load(path) for label, (path, _) in candidates.items()}
    frame_sets = {tuple(entry["frames"]) for entry in loaded.values()}
    if len(frame_sets) != 1:
        raise ValueError("every candidate must be scored on the same frames")
    others = [label for label in candidates if label != reference]
    if not others:
        raise ValueError("need at least one candidate besides the reference")
    best = min(
        others, key=lambda label: (-loaded[label]["mean_pq"], candidates[label][1])
    )
    gain = loaded[best]["mean_pq"] - loaded[reference]["mean_pq"]
    return {
        "reference": reference,
        "margin": margin,
        "best": best,
        "best_steps": candidates[best][1],
        "gain": gain,
        "proceed": gain >= margin,
        "frames": next(iter(frame_sets)),
        "candidates": {
            label: {"steps": candidates[label][1], **loaded[label]}
            for label in candidates
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate", action="append", required=True, help="label=directory:steps"
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = {}
    for spec in args.candidate:
        label, rest = spec.split("=", 1)
        directory, steps = rest.rsplit(":", 1)
        candidates[label] = (Path(directory), int(steps))
    try:
        summary = compare(candidates, args.reference, args.margin)
    except ValueError as error:
        parser.error(str(error))
    with args.output.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{'setting':14s} {'steps':>6s} {'mean PQ':>8s} {'oracle PQ':>10s}")
    for label, entry in summary["candidates"].items():
        mark = " (reference)" if label == args.reference else ""
        print(
            f"{label:14s} {entry['steps']:6d} {entry['mean_pq']:8.3f} "
            f"{entry['mean_oracle_pq']:10.3f}{mark}"
        )
    verdict = "proceed" if summary["proceed"] else "stop"
    print(
        f"DECISION: {verdict} (best {summary['best']}, gain {summary['gain']:+.3f} "
        f"against a margin of {args.margin:.3f})"
    )


if __name__ == "__main__":
    main()
