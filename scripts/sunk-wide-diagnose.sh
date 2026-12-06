#!/bin/bash
# One bounded allocation: rerun the benchmark with per-candidate diagnostics on two
# sets of scorer weights, and check that each rerun reproduces its published scores.
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The diagnostic run must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The diagnostic run must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# == 7 ]]
cd -- "$1"
runtime=$2
predictrun=$3
weights_a=$4
metrics_a=$5
weights_b=$6
metrics_b=$7
baselines="$predictrun/baselines"
python="$runtime/.venv/bin/python"
[[ -x "$python" && -s "$weights_a" && -s "$metrics_a" && -s "$weights_b" && -s "$metrics_b" ]]
[[ -s "$baselines/scorer-eval.json" ]]
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
(cd -- "$baselines" && sha256sum -c --quiet baselines.sha256)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
one() {
    local label=$1 weights=$2 earlier=$3
    mark "benchmark with diagnostics: $label"
    "$python" -u -m omnimorphic.cli evaluate --device cuda --engineering-only \
        --manifest "$baselines/scorer-eval.json" --weights "$weights" --seed 0 \
        --diagnostics "records-$label.json" --output "metrics-$label.json"
    "$python" -u scripts/check_reproduction.py --earlier "$earlier" --rerun "metrics-$label.json"
}
one scorers-9 "$weights_a" "$metrics_a"
one scorers-51 "$weights_b" "$metrics_b"
sha256sum records-*.json metrics-*.json "$weights_a" "$weights_b" > outputs.sha256
mark 'diagnostics complete'
