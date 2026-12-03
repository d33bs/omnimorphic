# BlastoSPIM split audit and scorer diagnostics

December 3, 2026. The embryo-level split remains unlocked. This audit used public metadata and previously opened development data. No one was contacted. No published validation or test image or mask was opened.

## What the split audit found

The paper reports 573 BlastoSPIM 1.0 images from 31 embryos. It gives two examples of consecutive sequences: 89 and 100 frames.[1]
We matched all 573 frames in the four public ZIP indexes to the viewer across 55 series keys.[2][3]
The archive counts are 452 training, 31 validation, 60 low-signal test, and 30 moderate-signal test.
The paper separately reports 482 training images.[1]
The public train and validation indexes together contain 483 images, so the index does not settle exact model exposure.

Two groups in the public metadata match the reported sequence lengths. These are inferred links, not verified embryo IDs.[1][2][3]

| Candidate sequence | Viewer series keys | Timestamps | Publisher train / validation / moderate-signal test |
| --- | --- | --- | --- |
| 89 frames | F32, F33, F34, F35, F37, F38, F39, F40 | 50–138 without gaps | 79 / 6 / 4 |
| 100 frames | F41, F42, F43, F44, F45, F46, F47, F48, F49 | 50–149 without gaps | 90 / 5 / 5 |

Both candidates share the same uncompressed image and mask byte sizes. F55 has the same sizes, but its timestamps are 184–186. File size cannot link F55 to an embryo or distinguish the two candidate embryos. The previous provisional allocation put members of both candidate sequences on more than one side of the split.

The publisher supplement, Figshare file index, and processing repository did not provide a series-to-embryo table.[4][5][6]
In the supplement text, `F1` refers to the score, not a viewer series.[4]
The Figshare API returned 500 array files and no separate metadata file.[5]
That endpoint is not the complete 1.0 archive inventory.

The local exposure check identified 11 series opened for engineering, including seven assigned outside `train` in the old provisional allocation: F1, F2, F11, F19, F22, F23, and F27. Keep the 11 series out of both scientific validation and test. Keep suspected aliases together or exclude them. Do not use the old allocation or the publisher image-level split as proof of embryo independence. Keep the published StarDist weights out of an independence claim until their input exposure is audited.

## Why CoreWeave job 69 did not improve segmentation

The diagnostic replay used job 69 weights and the existing development crops. It reproduced the recorded crop PQ (panoptic quality) for both learned methods. For native H9_002 it used the original CUDA scores from Parquet and matched the observed no-edit result. The figures below are diagnostics, not held-out performance.

| Development crop | Baseline PQ | Direct PQ | Predictive PQ | Local oracle PQ |
| --- | ---: | ---: | ---: | ---: |
| H10_015 | 0.835 | 0.356 | 0.835 | 0.864 |
| H9_002 | 0.744 | 0.154 | 0.744 | 0.755 |

The direct model ranked `delete` first in all 16 regions across the two crops. The benchmark accepted 13 deletions. It accepted seven on H9_002, leaving one matched nucleus out of eight.

The scorer training targets do not explain that pattern. We traced the exact patches that the 16 scorer steps used (volume `step % 4`, patch `step % patches_available`). Fourteen steps used real-baseline patches. In those, `delete` was the unique best option in 4 steps and `grow-z` in 5. Two steps were all-tied, and one each favored `split`, `grow-x`, and `keep`. Among 13 steps with a `delete` candidate, `delete` beat `keep` in 5, tied in 3, and lost in 5. The ranking looks like a fixed offset per action, not a response to the region. This fits a 16-step, width-4 model. We did not test that directly. A trace of the first four patches per volume gave different counts and was wrong. It used the wrong patch indices and is not kept.

The predictive model ranked `grow-z` first in all 16 crop regions and all eight native H9_002 regions. On the crops, the ambiguity margin blocked every edit. On native H9_002, each score gain was below the 0.01 threshold. Removing both gates would drop native PQ from 0.744 to 0.603, even though detection still matched all eight nuclei. The local oracle reached 0.755 using the same proposals. The problem is choosing the right proposal, not a threshold that is too strict.

## Next bounded experiment

- Keep the baseline as an explicit no-edit option when selecting a method configuration on development data.
- Compare region-local training patches with inference regions before changing model width or adding more steps.
- Balance a small set of useful deletions, harmful deletions, and positive boundary edits. Log which examples actually reach the scorer.
- Measure how often the top-ranked edit improves on keep. Compare raw ranking, final PQ, and harmful edits with the unchanged baseline and local oracle.
- Keep the embargo on published validation and test data until a separate split decision.

## Sources

[1] [Nunley et al. (2024), Development: BlastoSPIM paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11574361)

[2] [Flatiron Institute: BlastoSPIM archive index](https://blastospim.flatironinstitute.org/html/series.html)

[3] [Flatiron Institute: viewer series and timestamp manifest](https://blastospim.flatironinstitute.org/data/manifest.json)

[4] [Nunley et al.: supplementary information](https://pmc-oa-opendata.s3.amazonaws.com/PMC11574361.1/develop-151-202817-s1.pdf)

[5] [Figshare: public file index for 26540593](https://api.figshare.com/v2/articles/26540593/files?page_size=500&page=1)

[6] [Princeton University: public processing pipeline](https://github.com/PrincetonUniversity/blastospim-processing-pipeline)
