"""Run the image-consistency check on frames already pulled for engineering.

Development frames: M3_005, H10_015, H9_002. Later-stage frames: the training
frames pulled earlier. Baselines are the fixed percentile-threshold config tuned
on the development frames. Existing baseline files are used where present; the
rest are computed with the same function, which reproduces a stored baseline
exactly (checked on F22_023). Nothing here is held out, and the reference labels
only measure true quality.
"""

import argparse
import gzip
import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from omnimorphic.consistency import Frame, analyze
from omnimorphic.data import prepare_image

SPACING = (2.0, 0.208, 0.208)
DEVELOPMENT = ("M3_005", "H10_015", "H9_002")
LATER_STAGE = (
    "F1_095",
    "F11_065",
    "F16_065",
    "F19_065",
    "F2_008",
    "F22_023",
    "F23_035",
    "F27_000",
)
CONFIG = {
    "sigma_zyx": (0.55, 3.0, 3.0),
    "percentile": 99.7,
    "min_voxels": 500,
    "max_voxels": 200_000,
}


def _probe():
    path = Path(__file__).with_name("development_baseline_probe.py")
    spec = importlib.util.spec_from_file_location("development_baseline_probe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gz(path: Path) -> np.ndarray:
    with gzip.GzipFile(path) as stream:
        return np.load(stream, allow_pickle=False)


def frames(pilot: Path, train: Path) -> Iterator[Frame]:
    threshold = _probe().thresholded_components
    for frame_id in DEVELOPMENT:
        raw = _gz(pilot / f"{frame_id}_image_0001.npy.gz")
        reference = _gz(pilot / f"{frame_id}_masks_0001.npy.gz")
        baseline, _ = threshold(raw, **CONFIG)
        yield _frame(frame_id, "development", raw, reference, baseline, "computed")
    for frame_id in LATER_STAGE:
        raw = np.load(train / f"{frame_id}.image.npy", allow_pickle=False)
        reference = np.load(train / f"{frame_id}.masks.npy", allow_pickle=False)
        stored = train / f"{frame_id}.baseline.npy"
        if stored.exists():
            baseline, source = np.load(stored, allow_pickle=False), "stored"
        else:
            baseline, source = threshold(raw, **CONFIG)[0], "computed"
        yield _frame(frame_id, "later_stage", raw, reference, baseline, source)


def _frame(frame_id, group, raw, reference, baseline, source) -> Frame:
    _, image, spacing, _ = prepare_image(raw, voxel_size_um=SPACING)
    return Frame(
        frame_id, group, image, baseline.astype(np.uint32), reference, spacing, source
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    result = analyze(frames(args.pilot, args.train))
    result = {
        "kind": "image_consistency_check",
        "engineering_only": True,
        "held_out": False,
        "baseline_config": {
            k: list(v) if isinstance(v, tuple) else v for k, v in CONFIG.items()
        },
        "voxel_size_um_zyx": list(SPACING),
        **result,
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for entry in result["frames"]:
        print(entry)


if __name__ == "__main__":
    main()
