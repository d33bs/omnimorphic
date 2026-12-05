#!/bin/bash
# One bounded allocation: benchmark E0-E5 only. Baselines, scorer weights and the
# frame list come from earlier runs that already passed; nothing is retrained.
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The scorer benchmark must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The scorer benchmark must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# == 6 ]]
cd -- "$1"
runtime=$2
baselines=$3
weights=$4
frames=$5
segmenter=$6
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
[[ -s "$weights" && -s "$frames" && -s "$segmenter" ]]
[[ -s "$baselines/prediction.json" && -s "$baselines/scorer-eval.json" ]]
[[ -s "$baselines/baselines.sha256" ]]
python="$runtime/.venv/bin/python"
[[ -x "$python" ]]
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
cli() { "$python" -u -m omnimorphic.cli "$@"; }
refit() { "$python" -u scripts/scorer_refit.py "$@"; }
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mark 'E0-E5 evaluation on the held-out frames'
cli evaluate --device cuda --engineering-only \
    --manifest "$baselines/scorer-eval.json" \
    --weights "$weights" --seed 0 --output scorer-metrics.json
mark 'read-back verification'
refit verify --frames "$frames" --metrics scorer-metrics.json --weights "$weights" \
    --segmenter "$segmenter" --baselines "$baselines" --receipt verified.json
sha256sum scorer-metrics.json verified.json "$weights" "$frames" \
    "$baselines/prediction.json" "$baselines/scorer-eval.json" > outputs.sha256
mark 'verified successfully'
