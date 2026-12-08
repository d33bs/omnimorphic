# Frozen boundary replication

This protocol tests whether the boundary improvement from job 183 carries over to embryos that were not used to develop the method. No new evaluation frames have been selected or opened. The protocol does not lift the embargo on the publisher's validation and test archives.

## Frozen inputs

Use these files without retraining or recalibration. Paths start at the repository root.

| Input | Path | SHA-256 |
| --- | --- | --- |
| Starting U-Net, job 144 | `artifacts/segmenter-wide-144/final/final/segmenter.safetensors` | `dda4bee72553fd4d51bb84b3fbb474a56256a081b9e848ab9399d91d041a2501` |
| Learned comparison bundle, job 148 | `artifacts/world-model-148/scorers.safetensors` | `6bb573186cb15117b71ef034aed79fbf62299809f932d3eba12f11c33396f88c` |
| Renderer and decision settings, job 183 | `artifacts/segmenter-wide-183/metrics-boundary-scorers-w9.json` | `93f24559dcbb50059015fc291e065fd7c2abba9b5f2bd4a0cbc38a7a07103745` |

Keep the U-Net preprocessing and instance conversion from job 144. Keep the candidate generation, spacing-aware boundary offsets, and score calculation from job 183. Pin the environment and record source and input checksums with the run. Use `evaluate --boundary-offsets --frozen-calibration` with the job 183 report. This mode scores test rows only. It does not read any train or validation volumes or refit settings. Use a verified scientific manifest with explicit annotation coverage and audited baseline exposure. Do not pass `--engineering-only` for this replication.

## Select embryos before opening images

1. Get an authoritative series-to-embryo map or per-frame identifiers. Match it to the archive inventory. Exclude missing or ambiguous identities rather than grouping by filename or size.
2. Exclude every embryo used for training, calibration, or development inspection in any prior run. Include baseline and scorer exposure and the frames used to choose or explain E9. The historical split audit is a starting point, not the complete exposure list.
3. Count eligible embryos before requesting compute or downloads. Use one frame per embryo: the lower median time point of the largest eligible series, breaking series-size ties by series key. If a series contains more than one embryo, apply this rule only to that embryo's verified frames. Select from archive metadata, not from images, masks, or predictions. Freeze the mapping source, exclusion audit, selected rows, split manifest, and download scope before opening any new payloads.

If no unused verified embryos remain in the permitted input set, stop. Do not substitute new frames from already exposed embryos. Any use of the publisher's validation or test images requires a separate decision.

## Primary comparison

Compare E9 with E3 on identical starting masks and annotation coverage. Report the signed paired panoptic-quality difference per embryo, its equal-embryo mean, and a paired 95% percentile bootstrap interval with seed 0 and 1,000 resamples. Report E0 (no edits) as a secondary comparison. Also report the number of embryos that improved, tied, or worsened and accepted trims that helped, tied, or harmed locally. Do not attribute the comparison to trimming alone: E9 changes the proposals, intensity scaling, and decision settings together.

Only call the gain replicated if the lower bound of the E9-minus-E3 interval is above zero. With fewer than three eligible embryos, report individual results only and make no replication claim. Do not change settings or add embryos in response to the observed score.

The [mapping request](contact-request-draft.md) is ready for review. The [exploratory result](world-model.md#boundary-benchmark-job-183) is separate from this replication.
