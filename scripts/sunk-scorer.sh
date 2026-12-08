#!/bin/bash
# One bounded allocation for retraining the scorers on segmenter-derived baselines.
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The scorer refit must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The scorer refit must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# == 4 ]] || { printf 'Pass: run staged-dir runtime staged-dir segmenter.\n' >&2; exit 1; }
cd -- "$1" || { printf 'The run directory %s does not exist.\n' "$1" >&2; exit 1; }
runtime=$2
staged=$3
segmenter=$4
fetched="$(dirname -- "$(dirname -- "$segmenter")")/data"
[[ -d "$fetched" ]] || { printf 'The fetched data directory %s is missing.\n' "$fetched" >&2; exit 1; }
python="$runtime/.venv/bin/python"
[[ -x "$python" ]] || { printf 'The runtime python %s is missing.\n' "$python" >&2; exit 1; }
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
(cd -- "$staged" && sha256sum -c "$1/staged-input.sha256")
[[ -s "$segmenter" ]] || { printf 'The segmenter weights %s are missing.\n' "$segmenter" >&2; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
refit() { "$python" -u scripts/scorer_refit.py "$@"; }
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mark 'real-input smoke on two staged frames'
refit predict --gpu --segmenter "$segmenter" --frames smoke-inputs-scorer.json \
    --data "$staged" --output smoke
cli() { "$python" -u -m omnimorphic.cli "$@"; }
cli train --device cuda --manifest smoke/scorer-train.json --steps 2 --width 4 \
    --seed 0 --output smoke/scorers.safetensors
cli evaluate --device cuda --engineering-only --manifest smoke/scorer-eval.json \
    --weights smoke/scorers.safetensors --seed 0 --output smoke/metrics.json
refit verify --frames smoke-inputs-scorer.json --metrics smoke/metrics.json \
    --weights smoke/scorers.safetensors --segmenter "$segmenter" --baselines smoke
mark 'predicting segmenter baselines for all 13 frames'
refit predict --gpu --segmenter "$segmenter" --frames docs/segmenter-pilot-inputs.json \
    --data "$staged" --data "$fetched" --output baselines
mark 'training the direct and predictive scorers'
cli train --device cuda --manifest baselines/scorer-train.json --steps 16 --width 4 \
    --seed 0 --checkpoint scorers.pt --checkpoint-interval 4 --output scorers.safetensors
mark 'E0-E5 evaluation on the held-out frames'
cli evaluate --device cuda --engineering-only --manifest baselines/scorer-eval.json \
    --weights scorers.safetensors --seed 0 --output scorer-metrics.json
mark 'read-back verification'
refit verify --frames docs/segmenter-pilot-inputs.json --metrics scorer-metrics.json \
    --weights scorers.safetensors --segmenter "$segmenter" --baselines baselines
sha256sum input-receipt.json smoke/verified.json smoke/metrics.json baselines/verified.json \
    scorer-metrics.json scorers.safetensors baselines/prediction.json > outputs.sha256
mark 'verified successfully'
