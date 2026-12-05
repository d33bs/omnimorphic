#!/bin/bash
# One bounded allocation: benchmark E0-E5 only, reusing persisted baselines and
# scorers from an earlier refit run (the training stage already passed there).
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
[[ $# == 4 ]]
cd -- "$1"
runtime=$2
prevrun=$3
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
[[ -s "$prevrun/scorers.safetensors" ]]
[[ -s "$prevrun/baselines/prediction.json" ]]
[[ -s "$prevrun/predict.baselines.sha256" || -s "$prevrun/baselines/baselines.sha256" ]]
python="$runtime/.venv/bin/python"
[[ -x "$python" ]]
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
cli() { "$python" -u -m omnimorphic.cli "$@"; }
refit() { "$python" -u scripts/scorer_refit.py "$@"; }
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mark 'E0-E5 evaluation on the held-out frames'
cli evaluate --device cuda --engineering-only \
    --manifest "$prevrun/baselines/scorer-eval.json" \
    --weights "$prevrun/scorers.safetensors" --seed 0 --output scorer-metrics.json
mark 'read-back verification'
refit verify --frames "$prevrun/docs/segmenter-pilot-inputs.json" \
    --metrics scorer-metrics.json --weights "$prevrun/scorers.safetensors" \
    --segmenter "$4" --baselines "$prevrun/baselines" --receipt verified.json
sha256sum scorer-metrics.json "$prevrun/scorers.safetensors" verified.json \
    "$prevrun/baselines/verified.json" > outputs.sha256
mark 'verified successfully'
