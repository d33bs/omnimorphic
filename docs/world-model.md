# Trained observation model

Omnimorphic has a trained prototype for one fluorescence channel. It predicts what the image would look like for each proposed change to a nucleus. It compares those predictions with the actual image and can keep the original labels. It does not predict how cells change over time or how they respond to interventions.

## Weights and evidence

CoreWeave job 148 trained the renderer and both scorers for 2,000 steps each on nine annotated BlastoSPIM volumes. The weights are published at [d33bs/omnimorphic on Hugging Face](https://huggingface.co/d33bs/omnimorphic) with the training receipt, validation-fitted calibrations, and checksums. The checksum-verified local copy is `artifacts/world-model-148/scorers.safetensors`. The same directory holds the training receipt, checksum, and a real-crop example. These artifacts are local and are not in Git.

On three validation frames, mean absolute error fell from 0.163 with the analytic renderer to 0.134 with the learned renderer. Better image prediction did not establish better segmentation. On six evaluation frames, the predictive scorer (E4) reached 0.324 mean panoptic quality, compared with 0.309 without edits. The paired 95% bootstrap interval for the difference was −0.012 to +0.039. The embryo groups are provisional, so these are engineering results, not independent accuracy estimates.

## Boundary benchmark (job 183)

E9 uses an analytic renderer and judges boundary moves on unclipped intensities, scaled to each object's brightness. The benchmark reuses the existing learned bundle for the comparison methods. It does not train a new renderer or scorer. The three validation frames set the decision thresholds and per-action offsets.

| Evaluation frame | No edits (E0) | Analytic evidence (E3) | Boundary evidence (E9) |
| --- | ---: | ---: | ---: |
| F46_112 | 0.217 | 0.250 | 0.372 |
| H4_015 | 0.548 | 0.548 | 0.534 |
| T1_005 | 0.357 | 0.544 | 0.642 |
| F28_005 | 0.269 | 0.298 | 0.546 |
| M14_014 | 0.454 | 0.507 | 0.613 |
| O_636 | 0.012 | 0.030 | 0.031 |
| Mean panoptic quality | 0.309 | 0.363 | 0.456 |

E9 improved on E3 in five of six frames. The paired mean difference was +0.093 (95% bootstrap interval +0.028 to +0.163). Of 33 accepted trims, 21 improved local PQ, 9 left it unchanged, and 3 made it worse. This comparison does not isolate the effect of trimming, unclipped intensity, or the separately chosen decision settings. The frames helped inform the design and their embryo groups are provisional, so this is not an independent accuracy estimate.

The run took 1 h 17 min 28 s on one B300. The checksum-verified results are in `artifacts/segmenter-wide-183/`. The complete E0–E8 metrics on all nine frames and the original candidate records match job 177 exactly. See the [frozen replication protocol](boundary-replication.md) for the independent test.

## External test and full-volume inference

Frozen E9 scored 0.056 against 0.508 for E3 on four independent BBBC050 embryos. It accepted only deletes and left three masks empty. See the [external benchmark](boundary-bbbc050.md) for per-embryo results. Keep E9 opt-in and inspect accepted edits before using the masks.

`segment --method boundary` runs E9 on CPU without learned weights. Provide the E9 benchmark report with `--calibration` and give physical voxel sizes in ZYX order. Use `--initial-labels` to supply starting masks, and add `--evidence` to save the predicted fluorescence and residual for each proposal. The exported residual uses the global renderer and clipped, normalized image. The raw scores for `trim` and `extend` instead use the object's own brightness scale on the unclipped image.

The full-volume export for `F28_005` is in `artifacts/boundary-inference/F28_005/`. Its 181 candidate scores and reasons match job 183 exactly. The output includes the original image, both label volumes, edit tables, predictions, and residuals.

The [interim report](../reports/summary.html#world-model) shows the learned predictor and the independent transfer failure side by side. The [worked figure](../reports/figures/world-model-example.png) also opens on its own. Regenerate the figure with `scripts/render_world_model_example.py` from the saved predictive export and checksummed BBBC050 inputs. The summary embeds that figure and reads the metrics directly from the saved run files.

## Run the learned example

From the repository root, run the command below against the saved crop and baseline labels. It does not use reference labels. Use a new output directory on each run. The output includes refined labels, candidate scores, predicted fluorescence, and signed residuals (observed minus predicted intensity).

```sh
model=artifacts/world-model-148
scratch=$(mktemp -d "${TMPDIR:?}/omnimorphic-world-model.XXXXXX")
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 uv run --frozen --extra learning python -m omnimorphic.cli segment \
  --device cpu \
  --image "$model/example/image.npy" \
  --initial-labels "$model/example/baseline.npy" \
  --voxel-size-um 2.0 0.208 0.208 \
  --weights "$model/scorers.safetensors" \
  --calibration "$model/calibration-E4.json" \
  --method predictive --evidence --image-id F28_005-crop \
  --output "$scratch/predictive"
```

The local read-back receipt is `artifacts/world-model-148/inference-verified.json`. The scores are not probabilities. The crop demonstrates that the saved weights run and that the outputs can be read. It does not measure accuracy.
