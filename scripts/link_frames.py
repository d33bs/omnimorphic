"""Gather staged frames from several directories into one directory of symlinks.

The pilot scripts read every frame from a single data directory, but the frames
come from different earlier pulls. The first source that holds a file wins.
Nothing is created unless every frame in the manifest can be found.
"""

import argparse
from pathlib import Path

from omnimorphic.segmenter_pilot import pilot_rows

ROLES = ("image", "masks")


def link(manifest: Path, sources: list[Path], output: Path) -> int:
    found: dict[Path, Path] = {}
    missing = []
    for row in pilot_rows(manifest):
        for role in ROLES:
            name = f"{row['frame']}.{role}.npy"
            holder = next((s / name for s in sources if (s / name).is_file()), None)
            if holder is None:
                missing.append(name)
            else:
                found[output / name] = holder.resolve()
    if missing:
        raise ValueError(f"missing from every source: {', '.join(missing)}")
    output.mkdir(parents=True, exist_ok=False)
    for target, holder in found.items():
        target.symlink_to(holder)
    return len(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = link(args.manifest, args.source, args.output)
    except ValueError as error:
        parser.error(str(error))
    print(f"linked {count} files into {args.output.name}")


if __name__ == "__main__":
    main()
