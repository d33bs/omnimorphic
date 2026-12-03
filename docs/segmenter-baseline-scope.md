# Scope: does refinement have anything to fix?

December 3, 2026. This is a proposal. Nothing in it has run on the cluster.

## The question

Omnimorphic refines an existing segmentation with local edits. So far we tested it on a threshold baseline, and the learned scorers did not help. Before we spend more GPU time on scorers, we want two answers.

1. Does image consistency alone pick the right edit? That means rendering each candidate shape forward and comparing it to the real image. This needs no new segmenter and no GPU.
2. Does a real segmenter leave anything for refinement to fix? This part is optional, and it needs a new segmenter.

## What we know

- The BlastoSPIM paper reports F1 above 95% and PQ (panoptic quality) near 0.80 for StarDist-3D from the 8-cell to the 64-cell stage.[1]
- The same paper reports that Cellpose and RDCNet gave many false positives, and that two U-Net variants merged nuclei at later stages.[1] Those are the error types that delete and split edits could fix.
- Our two development images are 8-cell embryos. The threshold baseline finds all 8 nuclei on both, so there is almost nothing to fix.
- On four later-stage training frames the same baseline does badly. It scores PQ 0.11 to 0.33 on three frames with 33 to 40 reference nuclei, and it misses 21 to 28 of them. Local edits cannot create a missing nucleus. The numbers are in `artifacts/threshold-baseline-later-stage.json`.
- That baseline was tuned on 8-cell frames. It shows a weak baseline, not how hard the problem is.
- Benchmark method E3 (analytic renderer score) scored the same PQ as the unedited result on both development crops. That PQ cannot tell us whether its ranking carries signal.

So both tests so far were in regimes where refinement cannot show value. At the easy stage there is nothing to fix. At later stages the baseline is too poor to repair.

## Part 1: image consistency without a segmenter

This part is required. It runs on a laptop CPU and needs no cluster job.

1. Use the baseline outputs and reference labels we already have. That is three development frames and four later-stage training frames.
2. Generate candidates with the existing generator. For each candidate, record two numbers: the analytic renderer score (negative mean absolute error between the image and the rendered candidate), and the true local quality (PQ against the reference).
3. Call a region informative when its candidates differ in true quality. Count them per edit type.
4. For each edit type, report how often the top-scored option beats keep, ties it, or loses to it. Also report the rank correlation between score and true quality inside each region.
5. Remove all gates. Gates hide the ranking, which is the thing we want to see.

Proposed rule, for you to set: an edit type has signal if it has at least 10 informative regions and its top-scored option beats keep more often than it loses. If no edit type has signal, stop adding scorers or modalities. Fix the renderer first.

If there are fewer than 10 informative regions for most edit types, the test is underpowered. That is the trigger for Part 2.

## Part 2 (optional): a real segmenter baseline

Run this only if Part 1 is underpowered, or if you want a headroom number on realistic errors.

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
6. Run one GPU job for training and inference. Proposed limits: one B300, 48 GiB, 30 minutes, in a new run subdirectory of the existing project directory. This is an estimate, not a measurement. It needs your approval before submission.

Decision rule for Part 2, proposed. Use the mean gain from the oracle over the unedited result, across held-out groups.

- Below 0.02 PQ: refinement has little to fix. Stop selling it as an accuracy method. Reframe the project around alternatives and evidence.
- 0.02 to 0.05 PQ: marginal. Train the scorers once with patches that match inference, then decide.
- Above 0.05 PQ: refinement has real headroom. Retrain the scorers against this baseline.

A scorer then has to beat the unedited result across held-out groups. Report each group, not only the mean.

## Limits

- This is a feasibility test, not a benchmark. There will be few frames, and the embryo identities are unresolved.
- Part 1 uses candidates from a threshold baseline. Their errors may differ from a real segmenter's errors.
- A U-Net trained by us may make different errors from StarDist. A Part 2 conclusion applies to U-Net-like errors only.
- The plan named StarDist as the baseline (E0). Part 2 departs from that on purpose, for the reasons in the table.

## Sources

[1] [Nunley et al. (2024), Development: BlastoSPIM paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11574361)
