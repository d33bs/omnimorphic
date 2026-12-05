#!/bin/bash
# One bounded allocation: fetch the fresh test frames, predict baselines for every
# frame in the extended list, check that the earlier baselines reproduce exactly,
# and time a small benchmark on new frames before any long run is submitted.
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The extension stage must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The extension stage must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# == 6 ]]
cd -- "$1"
runtime=$2
staged=$3
prevrun=$4
segmenter=$5
weights=$6
fetched="$(dirname -- "$(dirname -- "$segmenter")")/data"
python="$runtime/.venv/bin/python"
[[ -x "$python" && -d "$staged" && -d "$fetched" ]]
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
(cd -- "$staged" && sha256sum -c "$prevrun/staged-input.sha256")
[[ -s "$segmenter" && -s "$weights" && -s "$prevrun/baselines/baselines.sha256" ]]
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
cli() { "$python" -u -m omnimorphic.cli "$@"; }
refit() { "$python" -u scripts/scorer_refit.py "$@"; }
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mark 'fetching the fresh archive frames'
"$python" -u scripts/fetch_segmenter_inputs.py \
    --manifest docs/segmenter-pilot-inputs-extra.json \
    --output data-new --staged "$staged" --receipt input-receipt-new.json
mark 'predicting baselines for every frame in the extended list'
refit predict --gpu --segmenter "$segmenter" \
    --frames docs/segmenter-pilot-inputs-extended.json \
    --data "$staged" --data "$fetched" --data data-new --output baselines
mark 'checking the baselines against their own ledger'
(cd -- baselines && sha256sum -c baselines.sha256)
mark 'checking that the earlier baselines reproduce exactly'
sort "$prevrun/baselines/baselines.sha256" > earlier.sorted
sort baselines/baselines.sha256 > current.sorted
expected=$(wc -l < earlier.sorted | tr -d ' ')
reproduced=$(comm -12 earlier.sorted current.sorted | wc -l | tr -d ' ')
{
    printf 'reproduced %s of %s earlier baselines byte for byte\n' "$reproduced" "$expected"
    comm -23 earlier.sorted current.sorted | sed 's/^/DIFFERS or missing: /'
} | tee baseline-reproduction.txt
mark 'timed smoke benchmark on the smallest new frame'
refit smoke-eval --eval-manifest baselines/scorer-eval.json \
    --validation T1_005 --test M14_014 --output smoke-eval.json
cli evaluate --device cuda --engineering-only --manifest smoke-eval.json \
    --weights "$weights" --seed 0 --output smoke-metrics.json
sha256sum input-receipt-new.json baselines/baselines.sha256 baselines/scorer-eval.json \
    baselines/prediction.json baseline-reproduction.txt smoke-eval.json \
    smoke-metrics.json > outputs.sha256
mark 'stage complete'
