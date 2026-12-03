"""Read back an Omnimorphic smoke and independently check values and links."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import zarr


def verify(output: Path, *, cuda: bool = False) -> dict:
    result = json.loads((output / "smoke.json").read_text())
    if cuda:
        if (result["node"], result["device"], result["gpu_count"]) != (
            "b300-135-019",
            "cuda",
            1,
        ):
            raise ValueError("Unexpected CUDA allocation in payload")
        if result["cuda_probe"] != [[7.0, 10.0], [15.0, 22.0]] or not result["job_id"]:
            raise ValueError("CUDA numerical or job identity check failed")
    labels_in = np.load(output / "baseline.npy", allow_pickle=False)
    image_in = np.load(output / "image.npy", allow_pickle=False)
    expected = {"analytic": result["hypotheses"]}
    if "learned_hypotheses" in result:
        expected["predictive"] = result["learned_hypotheses"]
        if len(result["gradients"]) != 3 or not all(
            math.isfinite(g) and g > 0 for g in result["gradients"]
        ):
            raise ValueError("Invalid model gradient evidence")
        if not (output / "smoke-weights.safetensors").is_file():
            raise ValueError("Inference tensors missing")
    elif cuda:
        raise ValueError("CUDA smoke has no learned result")
    for method, count in expected.items():
        source = output / method
        image = zarr.open_group(source / "image.ome.zarr", mode="r")
        np.testing.assert_array_equal(image["0"][:], image_in)
        np.testing.assert_array_equal(image["labels/baseline/0"][:], labels_in)
        selected = image["labels/omnimorphic/0"][:]
        objects = pq.read_table(source / "objects.parquet").to_pylist()
        if not objects or sum(
            row["volume_voxels"] for row in objects
        ) != np.count_nonzero(selected):
            raise ValueError(f"{method}: unexpected object volume")
        hypotheses = pq.read_table(source / "hypotheses.parquet").to_pylist()
        if len(hypotheses) != count or not hypotheses:
            raise ValueError(f"{method}: hypothesis count mismatch")
        alternatives = zarr.open_group(source / "alternatives.zarr", mode="r")
        rendered = zarr.open_group(source / "evidence.zarr", mode="r")
        for row in hypotheses:
            mask = alternatives[row["mask_reference"].split("::")[1]]
            evidence = rendered[row["evidence_reference"].split("::")[1]]
            if mask.shape != evidence["signed_residual"].shape or not math.isfinite(
                row["raw_score"]
            ):
                raise ValueError(f"{method}: invalid hypothesis evidence")
        if not (source / "run.json").is_file():
            raise ValueError(f"{method}: missing completion manifest")
    return {**result, "verified": sorted(expected)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.output, cuda=args.cuda), indent=2, allow_nan=False))
