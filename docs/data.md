# Engineering data pilot

This utility selects three to five image and mask pairs from distinct BlastoSPIM 1.0 specimen groups. It reads [Figshare article 26540593](https://api.figshare.com/v2/articles/26540593) metadata and records file IDs, compressed sizes, download URLs, and MD5 hashes. The article metadata identifies the files as CC0. The [series page](https://users.flatironinstitute.org/~awatters/blastospim/html/series.html) lists the specimen groups and identifies the Blast series as BlastoSPIM 2.0.

Run a metadata-only preview with explicit specimen names and a compressed byte limit:

```sh
python scripts/data_pilot.py M3_005 H10_015 H9_002 --max-bytes 100000000 --output pilot
```

Use specimen names that occur in the current Figshare metadata. Add `--download` to fetch the selected files into a fresh output directory. The utility checks each compressed size and MD5 hash, loads NPY data with pickle disabled, and checks image and label shapes. It rejects empty label volumes. It writes `ledger.json` with the pinned source records and `manifest.json` for engineering use.

Native axis order and voxel spacing are unknown until audited from source evidence. The manifest leaves both unset by default. After an axis and spacing audit, pass `--axes ZYX --spacing-um Z Y X` with the verified values. The utility records that declaration and does not transpose the arrays. The pilot ledger is inventory only; ingesting a pilot as ZYX requires a separate reviewed conversion. Do not infer axes from array shape.

The pilot manifest is **engineering only**. Its rows have no scientific train, validation, or test assignment. The [published native splits](https://users.flatironinstitute.org/~awatters/blastospim/html/series.html) and any later locked specimen split require a separate scientific audit. A published frame name alone does not establish its split or baseline exposure. Do not use this pilot as evidence of held-out performance.

A local engineering run verified all six compressed files (97,262,436 bytes) and exercised the train, E0–E5 evaluation, and export CLI on three 20 × 96 × 96 crops. The crops were centered on reference objects and used assumed axis order and spacing; the metrics and physical measurements are not scientific results. Local receipts and outputs are in `artifacts/blastospim-pilot` and `artifacts/blastospim-crop-smoke`.

## Native-volume development audit

ZIP central directories were read via HTTP byte ranges without downloading the full split archives. For all three development pairs, file sizes and CRC32 over the uncompressed NPY bytes agree with the matching published training archive entries. The publisher's viewer treats array axis 0 as depth, and the paper and dataset homepage document native `(Z, Y, X)` pitches of `(2.0, 0.208, 0.208)` µm. The full-volume pilot uses the publisher's annotation coverage declaration. Sources: [dataset viewer](https://blastospim.flatironinstitute.org/html/series.html) and Nunley et al., DOI `10.1242/dev.202817`.

The archive index contains 573 unique frames under 55 publisher series keys; no frame appears in more than one archive (verified from central-directory metadata). The publisher states [on the series page](https://blastospim.flatironinstitute.org/) that BlastoSPIM 1.0 spans **31 distinct embryos** across those 573 images ("not all of these 3D images come from different time series... one developing mouse embryo, we annotated 89 consecutive time-points"), so series keys are not embryo IDs. Measured additionally: every validation and test series family also appears in the training archive, and frame indices **interleave across splits at adjacent time indices** (F19: train 65, 68–75, val 66–67; T2: train 5, 7, 8, 10–14, 16, val 6, 9, 15; similar in F26, F30, H9, M7).

The paper states the cause and intent directly: test sets were assembled by grouping annotated images by **developmental stage and foreground-background intensity difference**, each model "trained with data from 482 3D images", and "the train-test-validation split for all the models is specified on the BlastoSPIM website" (Nunley et al., Development 2024, DOI `10.1242/dev.202817`, [PMC11574361](https://europepmc.org/article/MED/39373366)). The publisher's split is therefore **image-level by design**, and image-level held-out is the most that can be claimed from published metadata. Embryo-level disjointness is not established: time-adjacent frames of the same acquisition land in different archives.

Consequences for this project, per the plan's leakage rules:

- The train archives are usable now for engineering training; they are the publisher's own training images. Grouping rows by series in our manifests is a reasonable engineering grouping but does **not** constitute an embryo-safe guarantee.
- A scientific embryo-held-out claim requires reliable acquisition identities. An image-level evaluation needs a separate, explicit decision and cannot establish embryo independence. See the [follow-up split audit and scorer diagnostics](blastospim-split-and-failures.md).
- The published early-embryo StarDist model trained on BlastoSPIM 1.0. The paper and public ZIP counts do not establish exact frame exposure. Audit model inputs before use as an independent comparator.

Native pixel sizes are stated on the dataset homepage itself: "Each image has an xy-resolution of 0.208 micron and a z-resolution of 2.0 microns" — matching the `(2.0, 0.208, 0.208)` µm `(Z, Y, X)` pitch used in the full-volume pilots. Homepage counts agree with the paper: 573 annotated images and 11,708 nuclear instances (plus 116 polar bodies) in 1.0. The paper also matches our metric conventions: IoU ≥ 0.5 matching and panoptic quality.

See [development reports](reports.md) for the measured full-volume baseline and oracle.

## Train-split scale-up

Eight additional train-archive pairs (16 NPY members, 2.4 GB) were pulled via HTTP byte-range member extraction, each verified against the archive central-directory CRC32; receipts (SHA-256, sizes) are in `artifacts/blastospim-train-pull/receipt.json`. Note the website ZIP members are plain `.npy` (the gzip naming belongs to the Figshare set). Shapes confirm ZYX with z first (66–101 planes); images are uint16, masks uint8. F22_023 and F23_035 have identical dimensions but different bytes (verified).

A train-only manifest (`splits-train.json`) with explicit p99.7-percentile baseline label files feeds `omnimorphic train`. A CPU sanity run (4 volumes, 2 steps, width 4) completed with a checkpoint receipt (`weights.safetensors.training.json`, manifest SHA-256 recorded) and the reloaded bundle produced finite, varied direct and predictive scores on a fresh train volume. The published report `train-pilot-receipt` carries the run. Remaining caveats: no validation rows yet (renderer analytic-vs-learned selection is therefore absent in this run), one volume (F11_065) yielded only 3 baseline objects under the fixed config, and this is a mechanics check, not a quality result.
