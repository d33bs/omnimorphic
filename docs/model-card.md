# Model card: Omnimorphic prototype

**Status:** Research prototype. Trained single-channel weights exist (training job 148) and run on real microscopy data. No test has shown that the learned scorer improves segmentation over leaving the masks unchanged, so it is not ready for production use.

**What the model is:** A neural renderer predicts what a 3D fluorescence image would look like for each proposed local change to a nucleus mask (keep, delete, split, merge, grow, erode). Two matched rankers score the candidates from those predictions. The trained bundle also exports a small direct scorer. Output masks are chosen from the candidates by score; scores are not probabilities.

**Measured performance (engineering only):** On three validation crops, mean absolute image error was 0.134 with the learned renderer versus 0.163 with the fixed analytic renderer, so the learned renderer predicts the image better. Better prediction did not establish better segmentation: on six evaluation frames the predictive scorer reached 0.324 mean panoptic quality (PQ) against 0.309 for no edits, with a paired 95% bootstrap interval of −0.012 to +0.039. Results are exploratory; the evaluation frames were seen during method design, and embryo identity groups are provisional. A separate boundary-aware scoring variant (E9) improved those exploratory frames (0.456 versus 0.363 for the analytic evidence method) but failed a frozen external transfer test on four independent BBBC050 embryos (0.056 versus 0.508, deleting every predicted nucleus in three of four volumes). Full per-frame results are in the repository's reports.

**Intended use:** Research on 3D, single-channel fluorescence images with nuclear instance labels, specifically local refinement of a supplied segmentation or internal watershed. Research evaluation and development. Not for clinical or diagnostic use, tracking, multichannel prediction, or general cellular morphology modeling.

**Inputs and outputs:** Complete finite grayscale ZYX image, optional aligned uint32-compatible labels and `(z, y, x)` voxel spacing in micrometers. The output includes a chosen label volume, object measurements, alternative local masks and decision reasons. With evidence enabled, predicted observations and signed residuals are model outputs, not microscope acquisitions. Hypothesis scores and candidate ranges are not calibrated uncertainty estimates.

**Training:** Train the observation renderer and both rankers jointly from rendered candidate patches (job 148: 2,000 steps each, width 4, delete-weighted ranking loss, seed 0, on nine annotated BlastoSPIM training volumes). Train the observation renderer, select learned or analytic rendering on validation, freeze that renderer, and then train matched rankers from the same candidate pool. The direct ranker gets zero auxiliary channels; the predictive ranker receives the rendered patch and residual channels. The controlled comparison includes no refinement, a heuristic, direct and predictive scoring, analytic rendering, and an offline local candidate oracle. Test specimens must not be used to adjust settings. Normalization uses per-image intensity percentiles; no parameters are fitted per candidate.

**Files in this repository:**
- `scorers.safetensors`: the trained bundle (learned renderer plus direct and predictive rankers)
- `scorers.safetensors.training.json`: training receipt (recipe, step count, manifest checksum)
- `calibration-E4.json`, `calibration-E8.json`: evaluator gate settings and per-action score offsets fitted on validation frames only
- `inference-verified.json`: record of the reloaded-weights inference check on a real microscopy crop
- `weights.sha256`: checksums of the uploaded files

**Limitations:** The generator can omit the correct shape. Large ROIs may not be proposed. It proposes local splits, merges, deletions, and bounded one-axis boundary growth or one-voxel erosion, with one reconciliation pass. Boundary edits are coarse and are not a general boundary displacement model. The uncertainty is conditional on candidates actually generated. Full inputs and alternatives are in memory. Baseline and renderer behavior depend on imaging and spacing assumptions. Scientific performance, exposure to external baseline weights, out-of-domain behavior, runtime at native scale, and the proposed improvement over direct scoring remain unverified. The present benchmark does not report confidence-ranked AP, sphericity, or complete rejected-edit morphology statistics.

**Provenance:** Weights were trained on the public BlastoSPIM 1.0 training archive (CC0). The real-image export check used a crop of a staged training frame. Code and weights: BSD-3-Clause; see the linked repository.
