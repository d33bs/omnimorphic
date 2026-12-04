#!/bin/bash
# One bounded allocation: long delete-weighted scorer training, reusing the
# already-verified baselines from an earlier refit run via hardlinks.
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The long refit must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The long refit must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# == 4 ]]
cd -- "$1"
runtime=$2
prevbase=$3
segmenter=$4
steps=${STEPS:?Pass STEPS in the job environment}
python="$runtime/.venv/bin/python"
[[ -x "$python" ]]
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
[[ -s "$prevbase/baselines/scorer-train.json" && -s "$prevbase/baselines/prediction.json" ]]
mkdir baselines
cp -al "$prevbase/baselines/." baselines/
[[ -s "$segmenter" ]]
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
cli() { "$python" -u -m omnimorphic.cli "$@"; }
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mark 'two-step smoke with the delete weight'
mkdir -p smoke-long
cli train --device cuda --manifest baselines/scorer-train.json --steps 2 --width 4 \
    --seed 0 --delete-weight 4 --checkpoint smoke-long/checkpoint.pt \
    --checkpoint-interval 1 --output smoke-long/scorers.safetensors
mark "resuming to $steps delete-weighted steps"
cli train --device cuda --manifest baselines/scorer-train.json --steps "$steps" \
    --width 4 --seed 0 --delete-weight 4 --resume --checkpoint smoke-long/checkpoint.pt \
    --checkpoint-interval 25 --output scorers-long.safetensors
mark 'reload check'
"$python" - <<'EOF'
import json
import sys
sys.path.insert(0, "src")
from omnimorphic.learning import LearnedBundle

receipt = json.loads(open("scorers-long.safetensors.training.json").read())
assert receipt["steps"] == int(__import__("os").environ["STEPS"]), receipt
assert receipt["delete_weight"] == 4.0, receipt
LearnedBundle.load("scorers-long.safetensors", device="cpu")
print("weights reload with delete weight", receipt["delete_weight"])
EOF
sha256sum scorers-long.safetensors "scorers-long.safetensors.training.json" baselines/verified.json \
    baselines/prediction.json baselines/scorer-train.json > outputs.sha256
mark 'training verified'
