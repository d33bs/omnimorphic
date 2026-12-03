# Scope: does refinement have anything to fix?

Status: Part 1 is complete on CPU. Part 2 is pending.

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

Pending. The proposal below describes how to measure room for improvement on errors from a real segmenter.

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
