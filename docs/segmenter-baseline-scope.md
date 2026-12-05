# Scope: does refinement have anything to fix?

Status: Part 1 is complete on CPU. Part 2 ran as a feasibility pilot on SUNK job 90; see below.

## The question

Omnimorphic refines an existing segmentation with local edits. So far we tested it on a threshold baseline, and the learned scorers did not help. Before we spend more GPU time on scorers, we want two answers.

1. Does image consistency alone pick the right edit? That means rendering each candidate shape forward and comparing it to the real image. This needs no new segmenter and no GPU.
2. Does a real segmenter leave anything for refinement to fix? This part is optional, and it needs a new segmenter.

## What we know

- The BlastoSPIM paper reports F1 above 95% and PQ (panoptic quality) near 0.80 for StarDist-3D from the 8-cell to the 64-cell stage.[1]
- The same paper reports that Cellpose and RDCNet gave many false positives, and that two U-Net variants merged nuclei at later stages.[1] Those are the error types that delete and split edits could fix.
- Our two development images are 8-cell embryos. The threshold baseline finds all 8 nuclei on both, so there is almost nothing to fix.
- An earlier check used four training-archive frames. On the three denser frames (33 to 40 reference nuclei), the baseline scores PQ 0.11 to 0.33 and misses 21 to 28 nuclei. Local edits cannot create a missing nucleus. The numbers are in `artifacts/threshold-baseline-later-stage.json`.
- That baseline was tuned on 8-cell frames. It shows a weak baseline, not how hard the problem is.
- Benchmark method E3 (analytic renderer score) scored the same PQ as the unedited result on both development crops. That PQ cannot tell us whether its ranking carries signal.

The earlier checks did not measure how much refinement can help a real segmenter. The easy frames had little to fix. On denser frames, these local edits cannot recover nuclei that the threshold baseline missed.

## Part 1: image consistency without a segmenter

The CPU run used three development frames and eight additional training-archive frames with the same fixed threshold baseline. The extra frames span stages. For example, `F11_065` has two reference nuclei. Each renderer scored 1,172 candidates, including keep, across 179 local regions.

The analytic renderer converts candidate masks into images. Without gates, the candidate with the smallest mean absolute intensity error ranks first. The run compared the existing defaults with foreground and background intensities fit separately to each image and its baseline mask. Reference labels measured local PQ only.

Each edit type competed with keep, the unedited mask. A region was informative if the range of local PQ exceeded 0.01. The rule required at least 10 informative regions and more wins than losses. Mean local PQ change is relative to keep, including zero for regions where the renderer picked keep.

| Renderer | Informative grow regions | Better / tied / worse | Mean local PQ change |
| --- | ---: | ---: | ---: |
| Existing default | 102 | 67 / 3 / 32 | +0.121 |
| Per-image fit to baseline | 102 | 70 / 6 / 26 | +0.174 |

Grow was the only edit type to pass across all frames, at both the 0.01 and 0.001 PQ tolerances. It did not pass on the development subset alone. A random grow edit also beat keep more often than it lost in expectation (mean local change +0.060 at 0.01). A pass on this rule is therefore weak evidence, not a test of improvement over chance.

Delete and erode never outranked keep in informative regions. Split did not pass across all frames. The per-image fit picked one beneficial split among 48 informative regions on the extra archive frames at 0.01. Merge had too few informative regions (seven at 0.01, eight at 0.001). Median within-region Spearman rank correlation was 0.612 for the default and 0.712 for the fit, across 124 regions.

These are local rankings, not whole-volume improvement. The run did not apply the edits together. The frames were not held out and do not establish embryo independence. See the [saved run data](../reports/image-consistency.json) and [interim summary](../reports/summary.html#image-consistency). The JSON is a copy of `artifacts/image-consistency/check.json` from `scripts/image_consistency_check.py`.

## Part 2 (optional): a real segmenter baseline

Status: complete as a feasibility pilot (SUNK job 90). Results measured, decision met, caveats below.

### What ran

A small 3D U-Net (width 8, 500 steps) trained on nine training frames, predicted on four evaluation frames from four inferred embryo groups (`F30_006`, `F46_112`, `H4_015`, `T1_005`), and refined each prediction with the same local edits, scored once per frame against the reference labels (local oracle). The run, fetches, weighting, and per-group reporting follow this document's plan; the data manifest is [`segmenter-pilot-inputs.json`](segmenter-pilot-inputs.json). One frame per group:

| Frame | Baseline PQ | Oracle PQ | Gain | Baseline errors |
| --- | ---: | ---: | ---: | --- |
| F30_006 | 0.000 | 0.068 | +0.068 | 85 objects, all false positives |
| F46_112 | 0.000 | 0.026 | +0.026 | 30 objects, all false positives |
| H4_015 | 0.375 | 0.678 | +0.302 | 15 false positives, 2 merges |
| T1_005 | 0.072 | 0.304 | +0.232 | 38 false positives, 41 objects |

Group-weighted mean oracle gain: **+0.157**.

### What this means against the decision rule

The mean gain exceeds 0.05, the 'refinement has real headroom' branch: local edits fix parts of what this trained segmenter gets wrong, mostly deleted false positives and split merges. On the two frames where the model found essentially nothing, the oracle can only clean up small fragments of what was predicted wrong.

### Limits, unchanged

- One frame per inferred group. Group labels come from file-metadata similarity, not verified embryo identity, so nothing here is held-out science.
- A weak model can exaggerate headroom. On F30_006 and F46_112 the unedited model found no real nuclei; a stronger or stage-matched segmenter could shrink the apparent headroom.
- The oracle uses labels. No scorer has been run against this baseline; the next step per the rule would be retraining scorers on these errors.

Full per-frame numbers, error counts and the image-consistency rerun on these candidates are in the [job 90 snapshot](../reports/segmenter-baseline-job90/report.html) and `artifacts/segmenter-baseline-job90`.

### Scorer refit outcome (SUNK jobs 92–99, 102)

Following the decision rule above, the scorers were retrained against this baseline. Job 99 trained them on the nine training frames' candidate pools (direct and predictive, 16 steps, width 4, no evaluation frames used). Job 102 ran the full E0–E5 comparison on the held-out frames. Gate settings were selected on `F30_006` as validation; the reported test set was `F46_112`, `H4_015`, `T1_005`.

| Method | Test PQ | Per frame |
| --- | ---: | --- |
| E0 unedited U-Net baseline | 0.149 | F46 0.000, H4 0.375, T1 0.072 |
| E1 heuristic | 0.137 | F46 0.000, H4 0.317, T1 0.095 |
| E2 direct scorer (retrained) | 0.082 | F46 0.000, H4 0.246, T1 0.000 |
| E3 analytic renderer | 0.126 | F46 0.000, H4 0.280, T1 0.099 |
| E4 predictive scorer (retrained) | 0.000 | all three 0.000 |
| E5 reference oracle | 0.336 | F46 0.026, H4 0.678, T1 0.304 |

Every tested scorer again scored worse than doing nothing. The retrained direct scorer lost ground where the model had found real nuclei, the predictive scorer with the selected permissive gates removed essentially all nuclei, and only the label-using oracle captured the headroom. An image-consistency check on these same candidates showed that grow — the only passing edit type against the threshold baseline — now consistently loses against keep, and delete, the edit type with real headroom here, is indistinguishable from random deletion.

### Delete-weighted retrain (SUNK jobs 110 and 122)

In job 102 the direct scorer ranked delete first almost everywhere, and the predictive scorer with permissive gates removed nearly every object. Job 110 retrained both scorers on the same nine frames' candidate pools for 2,000 steps (instead of 16) and counted a delete-versus-other pair four times in the ranking loss. Job 122 then ran the same E0–E5 benchmark on the same test frames.

| Method | Job 102 test PQ | Job 122 test PQ | Job 122 per frame |
| --- | ---: | ---: | --- |
| E0 unedited U-Net baseline | 0.149 | 0.149 | F46 0.000, H4 0.375, T1 0.072 |
| E2 direct scorer | 0.082 | 0.082 | F46 0.000, H4 0.246, T1 0.000 |
| E4 predictive scorer | 0.000 | 0.160 | F46 0.029, H4 0.306, T1 0.144 |
| E5 reference oracle | 0.336 | 0.336 | F46 0.026, H4 0.678, T1 0.304 |

- The predictive scorer no longer removes everything. It beats the direct scorer by +0.078 PQ (95% bootstrap interval 0.029 to 0.144).
- It is not shown to beat doing nothing. Predictive minus baseline is +0.011 (interval −0.070 to +0.072, three frames, one per inferred group). It helped on two frames (F46 +0.029, T1 +0.072) and hurt on one (H4 −0.069).
- The direct scorer's PQ is identical to job 102, but its edits differ (false positives fell from 30 to 26 on F46 and from 41 to 36 on T1), so the new weights were used. Two of its three frames are at exactly 0, which hides the change.
- Still engineering-only on provisional groups. Nothing here is a held-out claim.

See the [job 122 snapshot](../reports/segmenter-scorers-122/report.html) and `artifacts/segmenter-scorers-122`.

### Larger test set (SUNK jobs 136 and 138)

Three test frames could not separate a gain of about +0.01 from noise, so the test set was extended with the only three groups the public train archive still had unused. The rule uses archive index metadata only, with no labels: take the median frame of each unused group's largest series, skipping any group that holds an exposed or unresolved series (`docs/segmenter-pilot-inputs-extended.json`, built by `scripts/extend_segmenter_inputs.py`). The new frames are `F28_005`, `M14_014` and `O_636`. Job 136 fetched them and predicted all 16 baselines; the 13 earlier baselines reproduced byte for byte. Job 138 then ran the same benchmark with the same weights, validation frame and gate settings. The three original test frames scored identically to job 122 on every method and metric.

| Method | Mean test PQ | Per frame |
| --- | ---: | --- |
| E0 unedited U-Net baseline | 0.105 | F46 0.000, H4 0.375, T1 0.072, F28 0.000, M14 0.183, O 0.000 |
| E2 direct scorer | 0.061 | F46 0.000, H4 0.246, T1 0.000, F28 0.000, M14 0.117, O 0.000 |
| E4 predictive scorer | 0.101 | F46 0.029, H4 0.306, T1 0.144, F28 0.000, M14 0.127, O 0.000 |
| E5 reference oracle | 0.241 | F46 0.026, H4 0.678, T1 0.304, F28 0.000, M14 0.441, O 0.000 |

- Predictive minus unedited baseline is −0.004 mean PQ (95% bootstrap interval −0.042 to +0.036, six specimens). The +0.011 on three frames was noise. The predictive scorer is better than the direct scorer by about +0.04 (interval 0.008 to 0.080).
- The predictive scorer beat the baseline on 2 frames (F46 +0.029, T1 +0.072), lost on 2 (H4 −0.070, M14 −0.056) and tied on 2.
- The U-Net matched no reference nucleus on 3 of 6 frames (`F46_112`, `F28_005`, `O_636`). Local edits cannot add a missing nucleus, so the oracle also scores about 0 there, and the comparison is decided on three frames: `H4_015`, `T1_005` and `M14_014`. The mean oracle gain is +0.136 (0.241 against 0.105), all from those three.
- This is engineering-only on provisional groups. Every unused group in the public train archive is now used.

See the [job 138 snapshot](../reports/segmenter-scorers-138/report.html) and `artifacts/segmenter-scorers-138`.

### Conclusion

The decision rule is met twice, with opposite readings. Refinement has quantified headroom on a real segmenter's errors (mean oracle gain +0.157, above 0.05), but neither the analytic renderer nor the retrained learned scorers have been shown to capture any of it over doing nothing. The 16-step scorers were harmful. The delete-weighted predictive scorer is no longer harmful, but it is not distinguishable from doing nothing: +0.011 on three test frames and −0.004 on six, with intervals that include zero both times. On half of the six frames the U-Net matched no nucleus, which no local edit can fix. As an accuracy method, local refinement remains unproven; the defensible deliverable is this negative result with the measured headroom, the failing mechanisms, and the still-unverified embryo grouping. See the [job 102](../reports/segmenter-scorers-102/report.html), [job 122](../reports/segmenter-scorers-122/report.html) and [job 138](../reports/segmenter-scorers-138/report.html) snapshots.

### Options beyond this pilot

- A. Cellpose 3D, pretrained, still unverified on the cluster; a cheap second baseline to compare error types.
- B. Retrain the scorers against this U-Net's candidates, per the decision rule. Cost similar to job 69 training.
- C. Improve the U-Net itself (more steps, stage-matched training mix). More compute, and it moves the target rather than testing refinement.

Option A was carried out (SUNK job 112). Pretrained Cellpose 4 (`cpsam_v2`, do_3D, diameter 67.6 px from the 14.06 µm reference mean, anisotropy 9.615) scored **PQ 0.146** on `H4_015` — 5 true positives, 20 false positives, 4 misses against 15 reference nuclei — below our U-Net's 0.375 on the same frame. The errors match the paper's report on Cellpose models: many false positives. This is an untuned single config on one frame and a lower bound rather than Cellpose's best. See the [job 112 snapshot](../reports/cellpose-cp4-112/report.html) and `artifacts/cellpose-job-112`.

Option B was carried out twice (see the scorer refit outcome and the delete-weighted retrain above). If work continues, the remaining plausible mechanisms are a stronger base segmenter (the U-Net and Cellpose both leave many false positives, and the U-Net matched nothing on half of the six test frames), more test specimens, and verified embryo groups before any scientific claim. The public train archive has no unused group left, so more test specimens need either verified embryo groups (to split inside the current groups) or an approved decision about the embargoed archives.

Embryo-map contact path: a ready-to-send request for the series-to-embryo mapping is in [`contact-request-draft.md`](contact-request-draft.md).


| Option | New dependency | Exposure to our frames | Cost and risk |
| --- | --- | --- | --- |
| A. Small 3D U-Net plus watershed, trained by us | None. The cluster environment already has PyTorch. | None. We choose the training frames. | One short GPU job. We write the code. It may be weaker than StarDist. |
| B. Cellpose 3D, pretrained | New package and a separate environment. | Not verified. | Cheap to run. The compute node may not allow downloads. |
| C. Published StarDist-3D model | TensorFlow in a separate environment. | Trained on the BlastoSPIM 1.0 training images, so it cannot be tested fairly on our frames. | Strongest baseline, but not a fair test. |

1. Start with option A. Add option B only if the cluster can install it.
2. Pull up to about 20 more frames from the training archive only, across distinct series and stages. Use the existing byte-range method with CRC checks. Do not open the validation or test archives.
3. Keep suspected same-embryo groups together. Series with consecutive time ranges and identical file sizes are likely one embryo: F22 with F23, H9 with H10, and M3 with M4. Our current "validation" and "test" images (H10_015, H9_002) are probably the same embryo.
4. Train the U-Net on the other groups. Run it on the held-out groups.
5. On each held-out frame, run the candidate generator and the reference oracle. Record PQ for the unedited result, PQ with the best local edits, and counts of false positives, misses, merges, and splits. Repeat Part 1 on these candidates.
6. SUNK job `90` was submitted on December 3, 2026. It requests one B300, 48 GiB of RAM, and 30 minutes of run time. Slurm can choose either approved node. The job must pass a small real-input smoke test before it downloads new frames or starts the full pilot.

Decision rule for Part 2, proposed. Use the mean gain from the oracle over the unedited result, across held-out groups.

- Below 0.02 PQ: refinement has little to fix. Stop selling it as an accuracy method. Reframe the project around alternatives and evidence.
- 0.02 to 0.05 PQ: marginal. Train the scorers once with patches that match inference, then decide.
- Above 0.05 PQ: refinement has real headroom. Retrain the scorers against this baseline.

A scorer then has to beat the unedited result across held-out groups. Report each group, not only the mean.

## Limits

- Part 1 is a feasibility check, not a benchmark. The embryo identities are unresolved.
- Part 1 uses candidates from a threshold baseline. Their errors may differ from a real segmenter's errors.
- A U-Net trained by us may make different errors from StarDist. A Part 2 conclusion applies to U-Net-like errors only.
- The plan named StarDist as the baseline (E0). Part 2 departs from that on purpose, for the reasons in the table.

## Sources

[1] [Nunley et al. (2024), Development: BlastoSPIM paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11574361)
