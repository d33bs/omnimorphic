#!/bin/bash
# One bounded allocation. Run the calibrated benchmark once with boundary moves
# (E9: trim and extend the object boundary by fixed distances in micrometers),
# recording every candidate of E1 to E8 and of E9. Offsets are fitted on the
# validation frames only. E1 to E8 are scored exactly as in the calibrated run.
# Usage: sunk-wide-boundary.sh RUN RUNTIME PREDICTRUN LABEL WEIGHTS
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The boundary run must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The boundary run must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# -eq 5 ]] || { printf 'Pass: run runtime predictrun label weights.\n' >&2; exit 1; }
cd -- "$1"
runtime=$2
predictrun=$3
label=$4
weights=$5
baselines="$predictrun/baselines"
python="$runtime/.venv/bin/python"
[[ -x "$python" && -s "$baselines/scorer-eval.json" ]]
[[ $label =~ ^[a-z0-9-]+$ ]] || { printf 'Bad label: %s\n' "$label" >&2; exit 1; }
[[ -s "$weights" ]] || { printf 'Missing weights for %s\n' "$label" >&2; exit 1; }
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
(cd -- "$baselines" && sha256sum -c --quiet baselines.sha256)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mark "calibrated benchmark with boundary moves: $label"
"$python" -u -m omnimorphic.cli evaluate --device cuda --engineering-only \
    --manifest "$baselines/scorer-eval.json" --weights "$weights" --seed 0 \
    --calibrate-actions --boundary-offsets \
    --diagnostics "records-boundary-$label.json" \
    --boundary-diagnostics "boundary-records-$label.json" \
    --output "metrics-boundary-$label.json"
sha256sum "$weights" >> weights.sha256
sha256sum records-boundary-*.json boundary-records-*.json metrics-boundary-*.json > outputs.sha256
mark 'boundary run complete'
