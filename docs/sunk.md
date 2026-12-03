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

The run is in `omni-segmenter-20261203T194439Z.jebbuJ/` under the existing project directory. It reuses the job 38 runtime and the six staged input pairs from job 69. The batch must pass the real-input smoke test before it fetches the seven new frame pairs from the training archive. See the [input manifest](segmenter-pilot-inputs.json) and [evaluation scope](segmenter-baseline-scope.md). No result is available at submission time.

A successful job has a passing `pilot/verified.json` and a matching `outputs.sha256`. Check both in addition to the terminal Slurm state.
