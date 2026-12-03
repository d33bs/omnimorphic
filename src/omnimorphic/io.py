"""OME-NGFF 0.4 and Arrow evidence for one prediction."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zarr

OBJECTS = pa.schema(
    [
        ("image_id", pa.string()),
        ("label_id", pa.uint32()),
        *((f"centroid_{axis}", pa.float64()) for axis in "zyx"),
        ("volume_voxels", pa.int64()),
        ("volume_um3", pa.float64()),
        ("max_diameter_um", pa.float64()),
        ("review_flag", pa.bool_()),
        ("region_id", pa.string()),
    ]
)
HYPOTHESES = pa.schema(
    [
        *(
            (key, pa.string())
            for key in (
                "image_id",
                "region_id",
                "hypothesis_id",
                "parent_hypothesis_id",
                "action",
            )
        ),
        *(
            (f"{prefix}_{a}", pa.int64())
            for prefix in ("offset", "size")
            for a in "zyx"
        ),
        ("raw_score", pa.float64()),
        ("renderer_residual", pa.float64()),
        ("accepted", pa.bool_()),
        ("reason", pa.string()),
        ("mask_reference", pa.string()),
        ("evidence_reference", pa.string()),
        ("candidate_count", pa.int32()),
        (
            "candidate_volume_summary",
            pa.struct(
                [
                    ("object_count", pa.int32()),
                    ("foreground_voxels", pa.int64()),
                    ("min_volume_voxels", pa.int64()),
                    ("max_volume_voxels", pa.int64()),
                    ("max_diameter_um", pa.float64()),
                ]
            ),
        ),
    ]
)
LINEAGE = pa.schema(
    [
        ("image_id", pa.string()),
        ("old_label_id", pa.uint32()),
        ("new_label_id", pa.uint32()),
        ("action", pa.string()),
        ("region_id", pa.string()),
        ("overlap_voxels", pa.int64()),
    ]
)
SENSITIVITY = pa.schema(
    [
        ("image_id", pa.string()),
        ("region_id", pa.string()),
        ("review_flag", pa.bool_()),
        ("candidate_count", pa.int32()),
        ("min_count", pa.int32()),
        ("max_count", pa.int32()),
        ("min_foreground_voxels", pa.int64()),
        ("max_foreground_voxels", pa.int64()),
        ("min_foreground_um3", pa.float64()),
        ("max_foreground_um3", pa.float64()),
        ("min_max_diameter_um", pa.float64()),
        ("max_max_diameter_um", pa.float64()),
    ]
)


def _array(group: zarr.Group, name: str, data: np.ndarray) -> zarr.Array:
    chunks = tuple(min(a, b) for a, b in zip(data.shape, (16, 128, 128), strict=True))
    return group.create_dataset(name, data=data, chunks=chunks, dimension_separator="/")


def _ngff(group: zarr.Group, data: np.ndarray, spacing: tuple | None) -> None:
    _array(group, "0", data)
    axes = [{"name": axis, "type": "space"} for axis in "zyx"]
    if spacing is not None:
        for axis in axes:
            axis["unit"] = "micrometer"
    group.attrs["multiscales"] = [
        {
            "version": "0.4",
            "name": group.name.rsplit("/", 1)[-1] or "image",
            "axes": axes,
            "datasets": [
                {
                    "path": "0",
                    "coordinateTransformations": [
                        {"type": "scale", "scale": list(spacing or (1, 1, 1))},
                    ],
                }
            ],
        }
    ]


@dataclass
class Result:
    """Prediction and experimental evidence; raw scores are not probabilities."""

    labels: np.ndarray
    objects: pa.Table
    hypotheses: pa.Table
    object_lineage: pa.Table
    sensitivity: pa.Table
    baseline: np.ndarray
    image: np.ndarray
    alternatives: dict[str, tuple[np.ndarray, tuple[int, ...]]]
    evidence: dict[str, tuple[np.ndarray, np.ndarray, tuple[int, ...]]]
    provenance: dict

    def save(self, path: str | Path) -> Path:
        """Write to a new run directory. The run manifest is written last."""
        output = Path(path)
        output.mkdir(parents=True, exist_ok=False)
        root = zarr.open_group(output / "image.ome.zarr", mode="w")
        spacing = self.provenance["voxel_size_um"]
        _ngff(root, self.image, spacing)
        group = root.create_group("labels")
        group.attrs["labels"] = ["baseline", "omnimorphic"]
        for name, data in (("baseline", self.baseline), ("omnimorphic", self.labels)):
            label = group.create_group(name)
            _ngff(label, data, spacing)
            label.attrs["image-label"] = {
                "version": "0.4",
                "source": {"image": "../../"},
            }
        alternatives = zarr.open_group(output / "alternatives.zarr", mode="w")
        for key, (data, offset) in self.alternatives.items():
            _array(alternatives, key, data).attrs.update(
                {"axes": "ZYX", "offset_zyx": offset}
            )
        if self.evidence:
            evidence = zarr.open_group(output / "evidence.zarr", mode="w")
            for key, (rendered, residual, offset) in self.evidence.items():
                roi = evidence.create_group(key)
                roi.attrs.update(
                    {
                        "axes": "ZYX",
                        "offset_zyx": offset,
                        "residual": "observed_normalized_minus_predicted",
                    }
                )
                _array(roi, "predicted_observation", rendered)
                _array(roi, "signed_residual", residual)
        for name in ("objects", "hypotheses", "object_lineage", "sensitivity"):
            pq.write_table(getattr(self, name), output / f"{name}.parquet")
        pending = output / "run.json.partial"
        pending.write_text(
            json.dumps(self.provenance, indent=2, allow_nan=False) + "\n"
        )
        pending.rename(output / "run.json")
        return output
