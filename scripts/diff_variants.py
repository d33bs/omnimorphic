"""Rebuild the model's label outputs on one development crop, for the diff figure.

Replays the job 69 weights on CPU. Each variant must reproduce the PQ that was
recorded for it, or the script stops. Needs the ``learning`` extra.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from omnimorphic.candidates import generate_candidates
from omnimorphic.data import load_manifest, prepare_image
from omnimorphic.diffview import classify_label_diff
from omnimorphic.learning import LearnedBundle
from omnimorphic.metrics import instance_metrics
from omnimorphic.refine import select_candidates

FRAME = "H9_002"


def main(data: Path, run: Path, output: Path) -> None:
    torch.set_num_threads(1)
    metrics = json.loads((run / "development-metrics.json").read_text())
    diagnostics = json.loads(
        (
            run.parent / "sunk-train-pilot-69-audit" / "failure-diagnostics.json"
        ).read_text()
    )
    (row,) = [
        r for r in load_manifest(data / "dev-benchmark.json") if r.image_id == FRAME
    ]
    raw, reference, initial, _ = row.load()
    assert reference is not None and initial is not None, (
        "manifest row needs labels and baseline"
    )
    _, image, spacing, _ = prepare_image(raw, voxel_size_um=row.voxel_size_um)
    bundle = LearnedBundle.load(run / "weights.safetensors", device="cpu")
    regions = generate_candidates(initial, spacing)
    scores = {
        method: {
            c.hypothesis_id: float(s)
            for r in regions
            for c, s in zip(
                r.candidates,
                bundle.score(method, r, image[r.roi], spacing)[0],
                strict=True,
            )
        }
        for method in ("direct", "predictive")
    }
    no_gates = {"threshold": 0.0, "ambiguity_margin": 0.0}
    variants = {
        "predictive_as_benchmarked": ("predictive", metrics["settings"]["E4"], "E4"),
        "predictive_without_gates": ("predictive", no_gates, None),
        "direct_as_benchmarked": ("direct", metrics["settings"]["E2"], "E2"),
    }
    expected_pq = {
        "predictive_without_gates": diagnostics["frames"][FRAME]["metrics"][
            "predictive"
        ]["zero_gates"]["pq"],
    }
    arrays = {"image": raw, "reference": reference, "initial": initial}
    meta = {
        "frame": FRAME,
        "spacing_zyx_um": list(spacing),
        "shape_zyx": list(raw.shape),
    }
    meta["initial_pq"] = instance_metrics(reference, initial)["pq"]
    meta["variants"] = {}
    for name, (method, settings, key) in variants.items():
        labels = select_candidates(initial, regions, scores[method], **settings).labels
        pq = instance_metrics(reference, labels)["pq"]
        want = metrics["test"]["methods"][key]["pq"] if key else expected_pq[name]
        assert abs(pq - want) < 1e-9, f"{name}: replayed PQ {pq} != recorded {want}"
        arrays[name] = labels
        meta["variants"][name] = {
            "method": method,
            "settings": settings,
            "pq": pq,
            "recorded_pq": want,
            "diff": classify_label_diff(initial, labels).counts(),
        }
    assert abs(meta["initial_pq"] - metrics["test"]["methods"]["E0"]["pq"]) < 1e-9
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / f"{FRAME}-variants.npz", allow_pickle=False, **arrays)
    with (output / f"{FRAME}-variants.json").open("w") as stream:
        json.dump(meta, stream, indent=2, allow_nan=False)
    print(json.dumps(meta["variants"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="dir with dev-benchmark.json"
    )
    parser.add_argument("--run", type=Path, required=True, help="job 69 artifact dir")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.data, args.run, args.output)
