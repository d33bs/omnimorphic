"""Compare benchmark runs: PQ, paired differences to E0, and across runs."""

import argparse
import json
from pathlib import Path

from omnimorphic.compare import summarize_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="append", required=True, help="LABEL=metrics.json"
    )
    parser.add_argument("--split", default="test", choices=("validation", "test"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    for item in args.run:
        label, _, path = item.partition("=")
        if not label or not path or label in runs:
            parser.error("pass distinct --run LABEL=path pairs")
        runs[label] = json.loads(Path(path).read_text())
    summary = summarize_runs(runs, args.split)
    with args.output.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
