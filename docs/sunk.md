# CoreWeave SUNK smoke test

The original smoke launcher runs only on `b300-135-019`. Do not use an unrestricted partition submission or the login host for workloads. The batch script refuses to run on a different node. No arrays, retries, or long jobs are implied by this smoke. The separate U-Net pilot below can use either approved B300 node.

Use a fresh private `omni-smoke-*` directory on approved storage. Stage only `src/omnimorphic/*.py`, `pyproject.toml`, `uv.lock`, the two `scripts/*smoke.sh` files, `scripts/verify_smoke.py`, a verified Linux x86_64 `uv` executable, and a `source-revision.txt` with the source revision and dirty marker if needed. From the stage root write `source.sha256` for all those files. The launcher and batch script both verify it. Make the scripts executable. Do not stage the local virtual environment or microscopy data for this smoke.

From the approved login context, with approved account and QoS:

```sh
bash "$RUN/scripts/submit-sunk-smoke.sh" preflight "$RUN" "$ACCOUNT" "$QOS"
bash "$RUN/scripts/submit-sunk-smoke.sh" submit "$RUN" "$ACCOUNT" "$QOS"
```

Submit only after local smoke passes, the request has been reviewed, and execution is approved. The request is one job, one node, one B300, two CPUs, 8 GiB of RAM, ten minutes of wall time, a queue deadline 25 minutes after submission, and no requeue. A fresh CUDA environment can transfer several GiB into the private stage directory; confirm capacity. The exact command and Slurm ID are kept in `submission.txt` and `job-id.txt`. If the ID file exists but is empty, reconcile by job name and time; do not submit again blindly.

Check terminal state and read back the outputs:

```sh
sacct -j "$JOB_ID" -o JobID,State,ExitCode,Elapsed,AllocTRES,NodeList
cd "$RUN"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/verify_smoke.py --cuda example
```

The validator checks device and node, the numeric CUDA probe, finite nonzero model gradients, and Zarr/Parquet output links. Job completion without a passing validator is not a pass.

## Verified engineering run

On December 2, 2026, SUNK job `38` on `b300-135-019` completed with exit `0:0` and elapsed time `00:02:42`, including the first environment install. The allocation was one B300, two CPUs, and 8 GiB RAM. The CUDA numerical check, two-step synthetic training, weight reload, and export verification passed. The checksum-verified copy is in `artifacts/sunk-smoke-38` in the local working tree. This job tested the staged source snapshot; later local review changed the renderer, crop sampling, and NGFF chunk layout. Those changes were checked locally, not with a second SUNK job. This is not a data-scale timing estimate or a scientific result.

## Real-data runs

On December 3, 2026 (UTC), two more jobs ran on `b300-135-019` with one B300, two CPUs, `0:0` exit, and independent read-back checks. Job `67` took 45 s: one real training volume, two steps, weights reloaded and scored on the GPU. Job `69` took 3 min 45 s with 48 GiB requested and about 22 GB peak resident memory: four train volumes plus one development validation volume, 16 steps, width 4, the E0–E5 comparison on two development crops, and a full-volume export. Both used the same locked environment from job 38. Results are under one project directory on shared home; local copies are in `artifacts/sunk-train-pilot-67`, `artifacts/sunk-train-pilot-69`, and `artifacts/sunk-train-pilot-69-audit`. These runs check the path, not model quality. See [`reports.md`](reports.md) and `reports/summary.html`.

## U-Net baseline pilot

On December 3, 2026, Slurm accepted job `90` on the `b300` partition. It can run on either `b300-135-019` or `b300-137-137`. It requests one node, one B300, two CPUs, 48 GiB of RAM, and 30 minutes of run time. There is no requeue or queue deadline.

Job `90` completed that evening in 4 min 41 s on `b300-137-137` with exit `0:0`. The real-input smoke passed, seven new frame pairs were fetched from the training archive with CRC checks, and the [U-Net baseline](segmenter-baseline-scope.md) pilot ran on CUDA with the independent read-back verification passing (`pilot/verified.json`). Checksum-verified copies are in `artifacts/segmenter-baseline-job90`. The large per-frame masks (3.6 GB) remain on the cluster. See [`reports.md`](reports.md) for the result snapshot.

## Results at a glance

- Evaluated on four provisional held-out frames, one per embryo group.
- Reference-guided local edits improved PQ on all four: `H4_015` 0.375 → 0.678, `T1_005` 0.072 → 0.304, and two frames that started at PQ 0.
- The group-weighted mean gain is +0.157, above the 0.05 'real headroom' threshold in the scope doc.
- On the two frames where the unedited model found no real nuclei (`F30_006`, `F46_112`: every predicted object a false positive), the gain is small local repair. The large gains are on `H4_015` and `T1_005`.
- One frame per group, and groups are inferred, not verified. This is a feasibility result, still not held-out science.

The run is in `omni-segmenter-20261203T194439Z.jebbuJ/` under the existing project directory. It reuses the job 38 runtime and the six staged input pairs from job 69. The batch must pass the real-input smoke test before it fetches the seven new frame pairs from the training archive. See the [input manifest](segmenter-pilot-inputs.json) and [evaluation scope](segmenter-baseline-scope.md). No result is available at submission time.

A successful job has a passing `pilot/verified.json` and a matching `outputs.sha256`. Check both in addition to the terminal Slurm state.

## Scorer refit on the U-Net baseline

Jobs 92–102 (December 3–4, 2026) carried the refit through: three failed launches from staging mistakes (`92` module path, `94` old node guard, `95`/`96` cross-directory manifest paths, `97` missing archive-frame data directory — each fixed and retried in a fresh run directory), job `99` completed the real-input smoke, predicted all 13 baselines, and trained the scorers before hitting its 1-hour cap during the benchmark, and jobs `100`/`101` hit 2-hour caps in the benchmark itself. Job `102` (evaluate-only, 4-hour cap) completed in 2 h 10 min with exit `0:0` and a passing read-back (`baselines/verified.json`). Result: all tested scorers remain worse than the unedited baseline (`E2` 0.082 vs `E0` 0.149, `E4` 0.000); see [`segmenter-baseline-scope.md`](segmenter-baseline-scope.md) and the [job 102 report](../reports/segmenter-scorers-102/report.html). Checksum-verified copies are in `artifacts/segmenter-scorers-102`. Estimated benchmark cost going forward: one B300, 2 CPUs, at least 3 hours.

Jobs 108–122 (December 4–5, 2026) retrained the scorers for 2,000 steps with a delete weight of 4 and benchmarked them again. Job `108` failed after under 2 minutes because the smoke step wrote its checkpoint into a directory that did not exist (fixed with `mkdir -p`). Job `110` (training only, reusing the verified baselines through hardlinks) completed in 43 minutes. Job `122` (evaluate-only, 4-hour cap) completed the benchmark in 2 h 16 min, then failed at read-back: `verify` wrote its receipt into the shared, hardlinked `baselines` directory, which already held one. The checks had passed; only the write collided. `scorer_refit.py verify` now takes `--receipt`, the eval script writes `verified.json` into its own run directory, and the read-back was re-run against the saved outputs and passed. Result: the predictive scorer improved from 0.000 to 0.160 test PQ against 0.149 for the unedited baseline, but the paired interval includes zero (see [`segmenter-baseline-scope.md`](segmenter-baseline-scope.md) and the [job 122 report](../reports/segmenter-scorers-122/report.html)). Checksum-verified copies are in `artifacts/segmenter-scorers-122`. Both B300 nodes are approved for these runs; the launchers pin `--nodelist=b300-135-019,b300-137-137`.

Jobs 131–138 (December 5, 2026) extended the test set from three to six frames. A stage job fetched three fresh archive frames (`docs/segmenter-pilot-inputs-extra.json`), predicted baselines for all 16 frames in `docs/segmenter-pilot-inputs-extended.json`, checked that the 13 earlier baselines reproduce byte for byte, and timed a small benchmark before any long run. Job `132` failed after under 2 minutes: the small benchmark manifest held baseline paths relative to a different folder (`smoke-eval` now writes absolute paths). Job `134` was cancelled by hand after 12 minutes. The small benchmark showed the gate search taking over ten minutes on the smallest frame, and a local profile put 15 of every 16 seconds of each whole-volume measurement in the label-pairing step (an all-pairs loop over the full volume). It now builds a sparse overlap table, returns the same matches, and is about 40 times faster on a real frame. Job `136` (stage, 5 min 40 s) then passed, and job `138` (benchmark, 14 min 24 s, 3-hour cap, 96 GB) completed with a passing read-back; the same benchmark took 2 h 16 min on three frames in job 122. The three original frames match job 122 on every method and metric, and the result is in the [job 138 report](../reports/segmenter-scorers-138/report.html). Job numbers `131`, `133`, `135` and `137` were `sbatch --test-only` preflights and ran nothing. The launchers now also verify, before submitting, that every file the read-back needs exists, and take the wall time and memory as arguments.

Jobs 139–144 (December 5, 2026) tested whether training the U-Net on many more frames lifts the baseline before the scorers are retrained. The selector (`scripts/select_training_frames.py`) took two frames per series from groups that are not test groups, plus one frame from each of two extra validation groups, using archive index metadata only. Job `140` (stage, 3 min 8 s) fetched the 44 new frames (2.26 GB compressed, about 11 GB on disk), linked all 60 frames into one directory and ran a 20-step timed smoke on 51 training volumes (17 GB peak memory). Job `142` (10 min 45 s) trained four settings and scored only the three validation frames: 9 volumes at 500 steps 0.110 mean PQ, 51 volumes at 500 steps 0.229, at 2000 steps 0.252, at 6000 steps 0.515. The rule fixed in advance (best setting must beat the reference by 0.05) chose 6000 steps. Job `144` (7 min 17 s) trained that setting once and scored all seven evaluation frames. On the six test frames the mean baseline PQ rose from 0.105 to 0.312, and every frame improved (paired mean +0.206, bootstrap 95% interval +0.125 to +0.270). Groups are still inferred, not verified embryos, so this is engineering-only. 6000 steps was the largest setting tried, so longer training is untested. Job numbers `139` and `141` and `143` were `sbatch --test-only` preflights. Checksum-verified metrics are in `artifacts/segmenter-wide-144`.

Jobs 145–148 (December 5, 2026) retrained the scorers against the 51-volume U-Net. Job `146` (stage, 8 min) predicted baselines for all 60 frames (3 min), then ran out of memory (`OUT_OF_MEMORY`, 192 GB) on a two-step scorer smoke over all 51 training frames, because scorer training holds every training volume at full resolution (about 4.8 GB per frame). `scorer_refit.py limit-train` now keeps the first N training rows. Job `148` (52 min, 96 GB, 60 GB peak) trained delete-weighted scorers (2,000 steps, width 4, delete weight 4) on the first 9 frames, benchmarked E0–E5 on the six test frames and passed the read-back. Result: unedited baseline 0.309, predictive scorer 0.324 (paired 95% interval [−0.012, +0.039]), direct scorer 0.130, oracle 0.491. The predictive scorer is not shown to beat doing nothing. The benchmark scores F28_005 at 0.269 while the segmenter run scored it at 0.282; the other five frames agree, and the difference is not explained. Job numbers `145` and `147` were `sbatch --test-only` preflights. Training the scorers on all 51 frames needs a lazy volume loader first.
