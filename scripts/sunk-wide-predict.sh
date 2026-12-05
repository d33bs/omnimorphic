#!/bin/bash
# One bounded allocation: predict baselines for every frame with the wide-training
# segmenter, then time a two-step scorer training run on all training frames before
# any long scorer training is submitted.
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The baseline prediction must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The baseline prediction must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# == 4 ]]
cd -- "$1"
runtime=$2
segmenter=$3
data=$4
python="$runtime/.venv/bin/python"
[[ -x "$python" && -s "$segmenter" && -d "$data" ]]
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
cli() { "$python" -u -m omnimorphic.cli "$@"; }
refit() { "$python" -u scripts/scorer_refit.py "$@"; }
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mark 'predicting baselines for every frame with the wide-training segmenter'
refit predict --gpu --segmenter "$segmenter" \
    --segmenter-name 'wide-training U-Net segmenter' \
    --frames docs/segmenter-pilot-inputs-wide-final.json --data "$data" --output baselines
mark 'checking the baselines against their own ledger'
(cd -- baselines && sha256sum -c --quiet baselines.sha256)
mark 'timed two-step scorer training on every training frame'
mkdir smoke
cli train --device cuda --manifest baselines/scorer-train.json --steps 2 --width 4 \
    --seed 0 --delete-weight 4 --checkpoint smoke/checkpoint.pt \
    --checkpoint-interval 1 --output smoke/scorers.safetensors
sha256sum baselines/baselines.sha256 baselines/scorer-train.json baselines/scorer-eval.json \
    baselines/prediction.json smoke/scorers.safetensors.training.json > outputs.sha256
mark 'predict stage complete'
