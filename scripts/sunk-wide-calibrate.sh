#!/bin/bash
# One bounded allocation. For each (label, weights) pair: check the learned renderer
# against the analytic one on validation frames, then run the E0-E5 benchmark with
# per-action score offsets fitted on validation only, recording every candidate.
# Usage: sunk-wide-calibrate.sh RUN RUNTIME PREDICTRUN LABEL WEIGHTS [LABEL WEIGHTS ...]
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The calibration run must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The calibration run must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# -ge 5 && $(( ($# - 3) % 2 )) == 0 ]] ||
    { printf 'Pass: run runtime predictrun and one or more label weights pairs.\n' >&2; exit 1; }
cd -- "$1"
runtime=$2
predictrun=$3
shift 3
baselines="$predictrun/baselines"
python="$runtime/.venv/bin/python"
[[ -x "$python" && -s "$baselines/scorer-eval.json" ]]
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
(cd -- "$baselines" && sha256sum -c --quiet baselines.sha256)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
while (( $# )); do
    label=$1
    weights=$2
    shift 2
    [[ $label =~ ^[a-z0-9-]+$ ]] || { printf 'Bad label: %s\n' "$label" >&2; exit 1; }
    [[ -s "$weights" ]] || { printf 'Missing weights for %s\n' "$label" >&2; exit 1; }
    mark "renderer check: $label"
    "$python" -u -m omnimorphic.cli renderer-check --device cuda \
        --manifest "$baselines/scorer-eval.json" --weights "$weights" --seed 0 \
        --output "renderer-$label.json"
    mark "uncalibrated benchmark with diagnostics: $label"
    "$python" -u -m omnimorphic.cli evaluate --device cuda --engineering-only \
        --manifest "$baselines/scorer-eval.json" --weights "$weights" --seed 0 \
        --diagnostics "records-$label.json" --output "metrics-$label.json"
    mark "calibrated benchmark with diagnostics: $label"
    "$python" -u -m omnimorphic.cli evaluate --device cuda --engineering-only \
        --manifest "$baselines/scorer-eval.json" --weights "$weights" --seed 0 \
        --calibrate-actions --diagnostics "records-cal-$label.json" \
        --output "metrics-cal-$label.json"
    sha256sum "$weights" >> weights.sha256
done
sha256sum renderer-*.json records-*.json metrics-*.json > outputs.sha256
mark 'calibration complete'
