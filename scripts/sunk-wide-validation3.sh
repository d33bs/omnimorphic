#!/bin/bash
# One bounded allocation: predict baselines with the wide U-Net so that three frames
# (F30_006, M3_006, F19_071) choose gate settings and offsets instead of one, then run
# the renderer check and the uncalibrated and calibrated benchmarks for each weights set.
# Usage: sunk-wide-validation3.sh RUN RUNTIME SEGMENTER DATA LABEL WEIGHTS [LABEL WEIGHTS ...]
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The validation run must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The validation run must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# -ge 6 && $(( ($# - 4) % 2 )) == 0 ]] ||
    { printf 'Pass: run runtime segmenter data and one or more label weights pairs.\n' >&2; exit 1; }
cd -- "$1"
runtime=$2
segmenter=$3
data=$4
shift 4
python="$runtime/.venv/bin/python"
[[ -x "$python" && -s "$segmenter" && -d "$data" ]]
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mark 'predicting baselines for every wide-manifest frame with the wide U-Net'
"$python" -u scripts/scorer_refit.py predict --gpu --segmenter "$segmenter" \
    --segmenter-name 'wide-training U-Net segmenter' \
    --frames docs/segmenter-pilot-inputs-wide.json --data "$data" --output baselines \
    --validation M3_006 --validation F19_071
(cd -- baselines && sha256sum -c --quiet baselines.sha256)
mark 'baselines verified'
exec bash scripts/sunk-wide-calibrate.sh "$PWD" "$runtime" "$PWD" "$@"
