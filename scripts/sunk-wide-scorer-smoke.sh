#!/bin/bash
# One bounded allocation: measure how scorer-training memory and setup time grow with
# the number of training frames. Two training steps only; no benchmark.
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The scorer smoke must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The scorer smoke must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# == 4 ]]
cd -- "$1"
runtime=$2
predictrun=$3
count=$4
[[ $count =~ ^[0-9]+$ ]] || { printf 'Frame count must be a whole number.\n' >&2; exit 1; }
baselines="$predictrun/baselines"
python="$runtime/.venv/bin/python"
[[ -x "$python" && -s "$baselines/scorer-train.json" ]]
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
(cd -- "$baselines" && sha256sum -c --quiet baselines.sha256)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mark "keeping the first $count training frames"
"$python" -u scripts/scorer_refit.py limit-train --manifest "$baselines/scorer-train.json" \
    --count "$count" --output scorer-train-limited.json
mkdir smoke
mark "two-step scorer training on $count frames"
"$python" -u -m omnimorphic.cli train --device cuda --manifest scorer-train-limited.json \
    --steps 2 --width 4 --seed 0 --delete-weight 4 --checkpoint smoke/checkpoint.pt \
    --checkpoint-interval 1 --output smoke/scorers.safetensors
sha256sum smoke/scorers.safetensors.training.json > outputs.sha256
mark 'scorer smoke complete'
