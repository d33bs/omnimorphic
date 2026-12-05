#!/bin/bash
# One bounded allocation: train the chosen setting once and score every evaluation
# frame, including the test frames, in the final manifest.
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The final run must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The final run must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# == 4 ]]
cd -- "$1"
runtime=$2
stagerun=$3
steps=$4
[[ $steps =~ ^[0-9]+$ ]] || { printf 'Steps must be a whole number.\n' >&2; exit 1; }
data="$stagerun/data-all"
python="$runtime/.venv/bin/python"
[[ -x "$python" && -d "$data" ]]
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
pilot() { "$python" -u scripts/segmenter_pilot.py "$@"; }
final=(--manifest docs/segmenter-pilot-inputs-wide-final.json --data "$data" --output final)
mark "training the chosen setting ($steps steps) and scoring every evaluation frame"
pilot "${final[@]}" --device cuda --steps "$steps" --patch 24 96 96 --batch-size 2 \
    --width 8 --seed 0
mark 'read-back verification'
pilot "${final[@]}" --verify
sha256sum final/metrics.json final/verified.json final/segmenter.safetensors \
    final/segmenter.json > outputs.sha256
mark 'final run complete'
