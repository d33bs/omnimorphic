"""Volume validation, deterministic normalization, and locked dataset manifests."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _spacing(value: Any) -> tuple[float, float, float]:
    if value is None:
        return (1.0, 1.0, 1.0)
    try:
        parts = tuple(float(x) for x in value)
    except (TypeError, ValueError) as exc:
        raise ValueError("voxel_size_um must contain three positive numbers") from exc
    if len(parts) != 3 or not all(np.isfinite(x) and x > 0 for x in parts):
        raise ValueError("voxel_size_um must contain three positive numbers")
    return parts


def prepare_image(
    image: np.ndarray, axes: str = "ZYX", voxel_size_um: Any = None
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], dict[str, Any]]:
    """Validate a complete ZYX image and scale its 1st/99th percentiles to [0, 1]."""
    raw = np.asarray(image)
    if axes != "ZYX" or raw.ndim != 3 or not all(raw.shape):
        raise ValueError("image must be a nonempty 3D ZYX array")
    if raw.dtype.kind not in "iuf" or not np.all(np.isfinite(raw)):
        raise ValueError("image must contain finite numeric values")
    spacing = _spacing(voxel_size_um)
    low, high = (float(x) for x in np.percentile(raw, (1, 99)))
    if high == low:
        normalized = np.zeros(raw.shape, dtype=np.float32)
    else:
        normalized = np.clip(
            (raw.astype(np.float64) - low) / (high - low), 0, 1
        ).astype(np.float32)
    return (
        raw,
        normalized,
        spacing,
        {"method": "percentile", "percentiles": (1, 99), "low": low, "high": high},
    )


def prepare_labels(labels: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Return ZYX instance labels with zero reserved for background."""
    array = np.asarray(labels)
    if len(shape) != 3 or array.shape != tuple(shape) or not all(array.shape):
        raise ValueError("labels must match the nonempty 3D image shape")
    if (
        array.dtype.kind not in "iu"
        or np.any(array < 0)
        or np.any(array > np.iinfo(np.uint32).max)
    ):
        raise ValueError("labels must be unsigned 32-bit integer values")
    return array.astype(np.uint32, copy=False)


def array_checksum(array: np.ndarray) -> str:
    """SHA-256 of dtype string, JSON shape, and C-order array bytes.

    Native byte order is preserved in the dtype and payload. Different layouts
    with equal logical values hash equally after conversion to C order.
    """
    value = np.asarray(array)
    if value.dtype.hasobject:
        raise ValueError("object arrays cannot be checksummed")
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode("ascii") + b"\n")
    digest.update(
        json.dumps(value.shape, separators=(",", ":")).encode("ascii") + b"\n"
    )
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def read_volume(path: str | Path, *, array_path: str | None = None) -> np.ndarray:
    """Read a local NPY, TIFF, or Zarr array without guessing axes."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".npy":
        if array_path is not None:
            raise ValueError("array_path applies only to Zarr groups")
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() in (".tif", ".tiff"):
        if array_path is not None:
            raise ValueError("array_path applies only to Zarr groups")
        import tifffile

        return tifffile.imread(path)
    if path.suffix == ".zarr":
        import zarr

        root = zarr.open(str(path), mode="r")
        if isinstance(root, zarr.Array):
            if array_path is not None:
                raise ValueError("array_path applies only to Zarr groups")
            return np.asarray(root)
        if array_path is None:
            multiscales = root.attrs.get("multiscales")
            if not isinstance(multiscales, list) or not multiscales:
                raise ValueError("Zarr group needs multiscales metadata or array_path")
            axes = multiscales[0].get("axes")
            if axes is not None:
                names = [
                    axis.get("name") if isinstance(axis, dict) else axis
                    for axis in axes
                ]
                if [str(name).lower() for name in names] != list("zyx"):
                    raise ValueError("Zarr axes must be ZYX")
            datasets = multiscales[0].get("datasets", [])
            if not datasets or not isinstance(datasets[0].get("path"), str):
                raise ValueError("Zarr multiscales needs a dataset path")
            array_path = datasets[0]["path"]
        if array_path.startswith("/") or ".." in Path(array_path).parts:
            raise ValueError("array_path must stay within the Zarr group")
        try:
            array = root[array_path]
        except KeyError as exc:
            raise ValueError("Zarr array_path does not exist") from exc
        if not isinstance(array, zarr.Array):
            raise ValueError("array_path must identify an array")
        return np.asarray(array)
    raise ValueError("volume must be .npy, .tif, .tiff, or .zarr")


@dataclass(frozen=True)
class ManifestRow:
    image_id: str
    specimen_id: str
    split: str
    image: Path
    labels: Path | None = None
    baseline: Path | None = None
    voxel_size_um: tuple[float, float, float] | None = None
    valid: Path | None = None
    baseline_source: str | None = None
    baseline_exposed_specimens: tuple[str, ...] | None = None
    source_provenance: str | None = None

    def load(
        self,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Load image, reference labels, baseline labels, and valid mask."""
        image = read_volume(self.image)
        if image.ndim != 3:
            raise ValueError("manifest image must be 3D")
        labels = (
            prepare_labels(read_volume(self.labels), image.shape)
            if self.labels
            else None
        )
        baseline = (
            prepare_labels(read_volume(self.baseline), image.shape)
            if self.baseline
            else None
        )
        valid = read_volume(self.valid) if self.valid else None
        if valid is not None and (
            valid.shape != image.shape or valid.dtype.kind != "b"
        ):
            raise ValueError("valid mask must be boolean and match image shape")
        return image, labels, baseline, valid


def _local_path(base: Path, value: Any) -> Path | None:
    if value in (None, ""):
        return None
    if not isinstance(value, str) or "://" in value:
        raise ValueError("manifest paths must be local strings")
    return (base / value).resolve()


def load_manifest(path: str | Path) -> tuple[ManifestRow, ...]:
    """Load JSON or CSV rows and enforce locked specimen splits.

    JSON can set ``scientific: true`` to require all three splits and audited
    held-out baseline exposure. Engineering manifests require an explicit
    ``baseline_provenance_opt_out: true`` when held-out audit is absent.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as stream:
            records = list(csv.DictReader(stream))
        scientific = False
        opt_out = False
    else:
        document = json.loads(path.read_text())
        if isinstance(document, list):
            records, scientific, opt_out = document, False, False
        elif isinstance(document, dict):
            records = document.get("rows")
            scientific = document.get("scientific", False)
            opt_out = document.get("baseline_provenance_opt_out", False)
        else:
            raise ValueError("manifest must contain rows")
    if not isinstance(records, list) or not records:
        raise ValueError("manifest must contain nonempty rows")
    rows = []
    seen_ids: set[str] = set()
    specimens: dict[str, str] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("manifest row must be an object")
        image_id = record.get("image_id")
        specimen_id = record.get("specimen_id")
        split = record.get("split")
        if not all(
            isinstance(x, str) and x.strip() for x in (image_id, specimen_id, split)
        ):
            raise ValueError("image_id, specimen_id, and split are required")
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation, or test")
        if image_id in seen_ids:
            raise ValueError("image_id must be unique")
        if specimen_id in specimens and specimens[specimen_id] != split:
            raise ValueError("specimen appears in multiple splits")
        seen_ids.add(image_id)
        specimens[specimen_id] = split
        image = _local_path(path.parent, record.get("image"))
        if image is None:
            raise ValueError("image path is required")
        exposure = record.get("baseline_exposed_specimens")
        if exposure is not None:
            if not isinstance(exposure, list) or not all(
                isinstance(x, str) for x in exposure
            ):
                raise ValueError("baseline_exposed_specimens must be a list of IDs")
            exposure = tuple(exposure)
        spacing = record.get("voxel_size_um")
        row = ManifestRow(
            image_id,
            specimen_id,
            split,
            image,
            _local_path(path.parent, record.get("labels")),
            _local_path(path.parent, record.get("baseline")),
            _spacing(spacing) if spacing is not None else None,
            _local_path(path.parent, record.get("valid")),
            record.get("baseline_source"),
            exposure,
            record.get("source_provenance"),
        )
        if split in ("validation", "test") and row.baseline is not None:
            if (not row.baseline_source or exposure is None) and not (
                opt_out and not scientific
            ):
                raise ValueError(
                    "held-out baseline needs audited provenance or engineering opt-out"
                )
            if exposure is not None and specimen_id in exposure:
                raise ValueError("baseline was exposed to held-out specimen")
        rows.append(row)
    if scientific and {r.split for r in rows} != {"train", "validation", "test"}:
        raise ValueError("scientific manifest needs train, validation, and test")
    return tuple(rows)
