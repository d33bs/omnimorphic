# BBBC050 external boundary test

This test measures transfer to an independent acquisition, not replication within BlastoSPIM. BBBC050 v2 was collected by the Funahashi Laboratory. The publisher lists four test embryos and provides manual instance masks under `GroundTruth_QCANet`. Use only the publisher's test folder and one frame per embryo: the lower median annotated time point. The archive indexes give `Emb1_t251`, `Emb2_t251`, `Emb3_t251`, and `Emb4_t251`. Fix this list before reading any pixel or label values.

Source: [Broad Bioimage Benchmark Collection, BBBC050 v2](https://bbbc.broadinstitute.org/BBBC050), Tokuoka et al. (2020), DOI `10.1038/s41540-020-00152-8`. The image and label license is CC BY 3.0, Akira Funahashi. The native voxel size is `(2.0, 0.8, 0.8)` µm in ZYX order.

## Fixed comparison

Use the job 144 U-Net without adapting its weights or its probability-to-instance configuration. Its input grid used 2.0 µm Z and 0.832 µm XY after block averaging. BBBC050's native grid is already close to this, so feed it at native resolution without another fourfold XY reduction. This is a fixed input adaptation for the external data. Use 1st and 99th percentile normalization and the trained patch size. Compare three methods on the identical starting masks and full annotated stack:

- E0: no edits.
- E3: the job 183 analytic renderer and decision configuration, with the standard proposals.
- E9: the same frozen renderer, with job 183's boundary proposals, boundary scoring and E9 decision configuration.

Do not refit any parameter. Freeze archive hashes, weights and calibration before scoring. Primary metric: paired E9 minus E3 panoptic quality, with each embryo weighted equally. Report a 95% paired percentile bootstrap interval (seed 0, 1,000 resamples), every embryo's score and count of starting matches. Report E0 and the number of accepted trims as secondary results. A positive lower bound supports transfer in this cohort only. If the interval includes zero, do not claim a gain. Missing objects cannot be recovered by these local edits. Report that limitation rather than retuning on the test set.

Archive SHA-256:

- `Images.zip`: `29f100abbfebfb1986b8e87eac091e86d8ec27cd8194f9a1c02c805e76b6dcd8`
- `GroundTruth.zip`: `1f19b308730dccf217c4d4dcf5745ad0fcde4eeb9f9c9306b2c8abd1fe73e5d1`

## Results

| Embryo | E0 PQ | E3 PQ | E9 PQ | E9 deletes | E9 trims |
| --- | ---: | ---: | ---: | ---: | ---: |
| Emb1 | 0.410 | 0.410 | 0.223 | 3 | 0 |
| Emb2 | 0.524 | 0.571 | 0.000 | 6 | 0 |
| Emb3 | 0.520 | 0.585 | 0.000 | 5 | 0 |
| Emb4 | 0.466 | 0.466 | 0.000 | 4 | 0 |
| Mean | 0.480 | 0.508 | 0.056 | | |

Frozen E9 lost to E3 on all four embryos. The paired mean difference was −0.452 (95% bootstrap interval −0.578 to −0.283). E9 accepted only deletes and left three masks empty. E0 matched 3, 5, 4, and 3 nuclei, respectively. The failure was in whole-method transfer: the comparison does not show whether boundary moves help when deletion is controlled. The dataset uses a different microscope, fluorescent marker, and sampling grid. This run does not isolate which difference mattered.

The frozen command is in `scripts/boundary_bbbc050.py`. Output is in `artifacts/boundary-bbbc050/results-frozen.json`. A second run reproduced the per-frame results and paired comparison exactly. Do not tune the method on these four embryos and report the new result as independent.

The [BlastoSPIM replication](boundary-replication.md) still requires verified embryo IDs. No BlastoSPIM validation or test archives are used here.
