# Prediction outputs

Each prediction directory is new, never replaced. `run.json` is written last; its absence means the run is incomplete.

- `image.ome.zarr`: NGFF 0.4 / Zarr v2. The raw image is in `0`. The registered label images are `labels/baseline/0` and `labels/omnimorphic/0`. Level 0 is native resolution; no pyramid is created. A scale of one without a unit denotes voxel-index coordinates when spacing is unavailable.
- `objects.parquet`: one row per chosen instance, with image and label IDs, centroid coordinates, voxel count, volume, maximum center-to-center physical diameter, and a review flag. Centroids are in micrometers when spacing is known, voxel indices otherwise. Missing physical measurements are null.
- `hypotheses.parquet`: one row per candidate. Contains region, hypothesis, parent keep ID, action, score, optional residual, acceptance, reason and exact local bounding box. `store::key` references are relative to the run root.
- `alternatives.zarr`: candidate-local `uint32` masks. Arrays store axis and offset attributes. They include nearby context and are not full alternative segmentations.
- `evidence.zarr`: optional predicted normalized patches and observed-minus-predicted residuals, alongside their local offsets. Direct scoring does not use these analytic preview patches.
- `object_lineage.parquet`: overlapping original and selected IDs and the edit that produced the selected object, or unchanged/deleted/created tracking.
- `sensitivity.parquet`: candidate ranges for local object count, occupied volume, and maximum diameter. These ranges are not confidence intervals.
- `run.json`: source identity where available, array checksum, spacing, normalization, baseline and weights checksums, decision settings, runtime, and warnings.

`uv run --locked --group reader pytest tests/test_artifacts.py` checks the export with an independent OME-Zarr reader as well as raw Zarr and Parquet read-back.
