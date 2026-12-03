import json

import numpy as np
import pytest

from omnimorphic.benchmark import run_benchmark


class Bundle:
    renderer_steps = 1

    def __init__(self):
        self.scorer_steps = {"direct": 1, "predictive": 1}
        self.seen = []

    def score(self, method, region, image, spacing):
        self.seen.append(
            (
                method,
                region.region_id,
                tuple(c.hypothesis_id for c in region.candidates),
            )
        )
        return [float(i) for i, _ in enumerate(region.candidates)], [0.0] * len(
            region.candidates
        )


def test_scientific_refusal_and_shared_candidates(tmp_path):
    image = np.zeros((3, 5, 9), np.float32)
    labels = np.zeros_like(image, dtype=np.uint32)
    labels[1, 2, 1:3] = 1
    labels[1, 2, 6:8] = 2
    rows = []
    for split in ("train", "validation", "test"):
        for kind, data in [("image", image), ("labels", labels), ("baseline", labels)]:
            np.save(tmp_path / f"{split}-{kind}.npy", data)
        rows.append(
            {
                "image_id": split,
                "specimen_id": split,
                "split": split,
                "image": f"{split}-image.npy",
                "labels": f"{split}-labels.npy",
                "baseline": f"{split}-baseline.npy",
                "voxel_size_um": [1, 1, 1],
                "baseline_source": "manual",
                "baseline_exposed_specimens": [],
            }
        )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"rows": rows, "scientific": False}))
    bundle = Bundle()
    with pytest.raises(ValueError, match="scientific"):
        run_benchmark(path, bundle)
    result = run_benchmark(path, bundle, engineering_only=True)
    assert set(result["test"]["methods"]) == {f"E{i}" for i in range(6)}
    assert result["test"]["methods"]["E0"]["pq"] == 1
    assert "local proposal oracle" in result["method_notes"]["E5"]
    direct = [ids for method, _, ids in bundle.seen if method == "direct"]
    predictive = [ids for method, _, ids in bundle.seen if method == "predictive"]
    assert direct == predictive
    json.dumps(result, allow_nan=False)
