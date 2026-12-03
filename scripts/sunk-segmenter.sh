#!/bin/bash
# One bounded allocation. Run a real-input smoke before downloading new rows.
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The pilot must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The pilot must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# == 3 ]]
cd -- "$1"
runtime=$2
staged=$3
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
(cd -- "$staged" && sha256sum -c "$1/staged-input.sha256")
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
python="$runtime/.venv/bin/python"
run_pilot() { "$python" -u scripts/segmenter_pilot.py "$@"; }
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mark 'real-input smoke'
smoke=(--manifest smoke-inputs.json --data "$staged" --output smoke)
run_pilot "${smoke[@]}" --device cuda --steps 2 --batch-size 1 --patch 16 48 48 --width 4 --seed 0
run_pilot "${smoke[@]}" --verify
mark 'fetching training archive members'
"$python" -u scripts/fetch_segmenter_inputs.py --manifest docs/segmenter-pilot-inputs.json \
    --output data --staged "$staged" --receipt input-receipt.json
mark 'provisional-group pilot'
pilot=(--manifest docs/segmenter-pilot-inputs.json --data data --output pilot)
run_pilot "${pilot[@]}" --device cuda --steps 500 --batch-size 2 --patch 24 96 96 --width 8 --seed 0
mark 'read-back verification'
run_pilot "${pilot[@]}" --verify
sha256sum input-receipt.json smoke/verified.json pilot/metrics.json pilot/verified.json \
    pilot/segmenter.json pilot/segmenter.safetensors pilot/*.npy > outputs.sha256
mark 'verified successfully'
