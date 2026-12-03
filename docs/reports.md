# HTML development reports

Committed, bounded snapshots live under [`reports/`](../reports/), one directory per report slug, each holding `report.html`, `summary.json`, and `metadata.json`. `reports/index.html` links to every slug, newest first. Open `reports/index.html` directly in a browser; no server, build step, or internet connection is required.

Each publish **overwrites** the previous snapshot for that slug: the repository tracks the most recent run per report, not a history. `metadata.json` records the exact run: UTC timestamp, git revision (with a `-dirty` suffix if the tree had uncommitted changes), the command that produced the input, its configuration, and the input file's SHA-256 and byte size. Oversized lists (for example per-candidate region diagnostics on a full volume) are capped in `summary.json`, with the true count preserved alongside — `report.html` renders from that capped summary, so the committed page stays under a few hundred KB even when the raw evaluation JSON is hundreds of megabytes.

Publish a new snapshot from any evaluation or data JSON file:

```sh
uv run --locked python -m omnimorphic.publish \
  --input runs/metrics.json --root reports --slug my-run \
  --title "My evaluation" --command "omnimorphic evaluate --manifest splits.json" \
  --config seed=0 --config scope=development_only
```

This also regenerates `reports/index.html`. Pass `--max-items` to change the per-list cap (default 200).

A plain `write_report`/`write_summary_report` call also works from Python; see [`src/omnimorphic/report.py`](../src/omnimorphic/report.py) and [`src/omnimorphic/publish.py`](../src/omnimorphic/publish.py).

## What the current snapshots show

- `native-watershed`: on the real `M3_005` volume, the unaudited watershed baseline matched 0 of 8 reference nuclei and produced 677,258 unmatched predictions (panoptic quality 0). Choosing among the generated split/merge proposals with the reference labels (E5, a local oracle) did not change that.
- `noise-filtered-baseline`: a fixed Gaussian-plus-Otsu baseline across three development volumes matched all 8 nuclei on `H10_015` (PQ 0.829) but stayed at 0 on the other two. The local oracle again added 0 PQ on all three.
- `development-baseline`: the tuned development configuration is a fixed percentile threshold (p99.7 on Gaussian-smoothed volumes): mean PQ **0.779** across all three volumes with perfect detection (8/8 matched, 0 false positives, 0 misses; M3_005 0.756, H10_015 0.835, H9_002 0.744). The candidate generator now also proposes bounded boundary edits (per-axis cap growth and one-voxel-shell erosion, in addition to split/merge/delete). The reference-guided oracle accepted 11 boundary edits — 9 grows across all three volumes plus 1 erosion — raising mean PQ to **0.801** (+0.023 paired over E0, positive on every volume). This is the first proposal set with measurable headroom on every development volume. Two-sided cap growth is coarse (accepting a grow can add an unneeded voxel on the opposite side), and remaining gains are boundary-shape refinements beyond ±1 voxel, which would need a finer proposal class or the learned scorer. The oracle is offline-only; the p99.7 config was chosen by a sweep on these same development volumes, so none of this is held-out evidence.
- `crop-smoke`: the earlier synthetic E0–E5 engineering smoke on 20 × 96 × 96 crops, kept for CLI/export regression reference.
- `gpu-development-eval-job69`, `gpu-training-job69`, `scorer-diagnostics-job69`, `scorer-training-targets-job69`: SUNK job 69 on one B300 (3 min 45 s). A GPU training run on four train volumes (16 steps, width 4), the E0–E5 comparison on two development crops, and replays of the saved weights. The learned direct scorer ranked `delete` first everywhere and cut PQ; the predictive scorer was fully gated and matched the baseline. `reports/summary.html` explains these and lists the limits. They are development results with n = 1 image per role, not held-out accuracy.
- `blastospim-split-audit-v4`: public-metadata audit. It replaces the earlier `blastospim-split-audit` snapshot, whose provisional allocation put already-opened series in validation and test. The embryo-level split is unresolved.

These are development-stage, engineering results, not held-out accuracy. See [`docs/data.md`](data.md) for the archive audit, [`docs/blastospim-split-and-failures.md`](blastospim-split-and-failures.md) for the split audit and scorer diagnostics, and [`docs/sunk.md`](sunk.md) for the SUNK runs. Regenerate `reports/summary.html` with `scripts/build_interim_summary.py` after changing the job 69 artifacts.
