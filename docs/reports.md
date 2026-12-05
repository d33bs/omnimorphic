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
- `segmenter-scorers-138`: the delete-weighted scorers on six test frames (jobs 110 + 136 + 138), the largest test set the public train archive allows. The predictive scorer scored 0.101 test PQ against 0.105 for doing nothing; the paired interval (−0.042 to +0.036) includes zero, so the earlier +0.011 on three frames was noise. The U-Net matched no nucleus on 3 of 6 frames, so no local edit could help there. The three original frames score identically to job 122. Engineering-only on provisional groups; not a held-out claim.
- `segmenter-scorers-122`: the first delete-weighted benchmark (jobs 110 + 122, three test frames; superseded by the six-frame `segmenter-scorers-138`). Kept as the record of the +0.011 reading.
- `cellpose-cp4-112`: the pretrained Cellpose 4 (`cpsam_v2`) 3D baseline, one frame (`H4_015`, 15 reference nuclei), one B300 (94.8 s eval). Untuned single config: PQ 0.146 (5 matches, 20 false positives, 4 misses), below our U-Net's 0.375 on the same frame, with the paper's described Cellpose pattern of many false positives. Read-back of saved labels reproduced the metrics exactly. Lower bound only — no sweep was run.
- `segmenter-scorers-102`: the retrained-scorer comparison over the segmenter-derived baselines (jobs 99 + 102). On the held-out test frames the direct scorer scored PQ 0.082 against 0.149 for doing nothing and the predictive scorer 0.000; heuristic (0.137), analytic (0.126), and the reference oracle (0.336) sit in between. Combined with the +0.157 mean oracle gain from job 90, this is the project's second negative result for refinement as an accuracy method, this time on a real segmenter's errors. Engineering-only: one frame per provisional group.
- `segmenter-baseline-job90`: the U-Net baseline pilot on one B300 (4 min 41 s). Four provisional held-out frames, one per inferred embryo group. The reference-guided local oracle improved PQ on all four (group-weighted mean +0.157), with the strongest gains where the model found real nuclei (H4_015 0.375 → 0.678, T1_005 0.072 → 0.304) and only local repair where the unedited model found none (F30_006, F46_112). Read-back verification passed (`verified.json`, weights SHA-256 `7c2ebfec…`). Feasibility only: one frame per group, groups inferred from file metadata, and a weak segmenter can inflate apparent headroom.


These are development-stage, engineering results, not held-out accuracy. See [`docs/data.md`](data.md) for the archive audit, [`docs/blastospim-split-and-failures.md`](blastospim-split-and-failures.md) for the split audit and scorer diagnostics, and [`docs/sunk.md`](sunk.md) for the SUNK runs. Regenerate `reports/summary.html` with `scripts/build_interim_summary.py` after changing the job 69 artifacts.
