#!/bin/bash
# One bounded allocation: train delete-weighted scorers against the baselines of the
# wide-training segmenter, benchmark E0-E5 on the test frames, and read the result back.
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
[[ $# == 6 ]]
cd -- "$1"
runtime=$2
predictrun=$3
segmenter=$4
steps=$5
count=$6
[[ $steps =~ ^[0-9]+$ && $count =~ ^[0-9]+$ ]] ||
    { printf 'Steps and frame count must be whole numbers.\n' >&2; exit 1; }
baselines="$predictrun/baselines"
python="$runtime/.venv/bin/python"
[[ -x "$python" && -s "$segmenter" ]]
[[ -s "$baselines/scorer-train.json" && -s "$baselines/scorer-eval.json" ]]
[[ -s "$baselines/prediction.json" && -s "$baselines/baselines.sha256" ]]
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
(cd -- "$baselines" && sha256sum -c --quiet baselines.sha256)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
cli() { "$python" -u -m omnimorphic.cli "$@"; }
refit() { "$python" -u scripts/scorer_refit.py "$@"; }
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mkdir ckpt
mark "keeping the first $count training frames for the scorers"
refit limit-train --manifest "$baselines/scorer-train.json" --count "$count" \
    --output scorer-train-limited.json
mark "training delete-weighted scorers ($steps steps)"
cli train --device cuda --manifest scorer-train-limited.json --steps "$steps" \
    --width 4 --seed 0 --delete-weight 4 --checkpoint ckpt/checkpoint.pt \
    --checkpoint-interval 100 --output scorers.safetensors
mark 'E0-E5 evaluation on the test frames'
cli evaluate --device cuda --engineering-only --manifest "$baselines/scorer-eval.json" \
    --weights scorers.safetensors --seed 0 --diagnostics scorer-records.json \
    --output scorer-metrics.json
mark 'read-back verification'
refit verify --frames docs/segmenter-pilot-inputs-wide-final.json \
    --metrics scorer-metrics.json --weights scorers.safetensors \
    --segmenter "$segmenter" --baselines "$baselines" --receipt verified.json
sha256sum scorers.safetensors scorers.safetensors.training.json scorer-train-limited.json \
    scorer-metrics.json scorer-records.json \
    verified.json "$baselines/prediction.json" "$baselines/scorer-eval.json" > outputs.sha256
mark 'scorer refit verified'
