#!/bin/bash
# One bounded allocation: train the candidate settings on the selection manifest and
# score only the validation frames. The test frames are not in that manifest.
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The candidate runs must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The candidate runs must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# == 3 ]]
cd -- "$1"
runtime=$2
stagerun=$3
data="$stagerun/data-all"
python="$runtime/.venv/bin/python"
[[ -x "$python" && -d "$data" ]]
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
pilot() { "$python" -u scripts/segmenter_pilot.py "$@"; }
common=(--manifest docs/segmenter-pilot-inputs-wide-selection.json --data "$data"
        --device cuda --patch 24 96 96 --batch-size 2 --width 8 --seed 0
        --only F30_006 --only M3_006 --only F19_071)
candidate() {
    local label=$1 steps=$2
    shift 2
    mark "training $label ($steps steps)"
    pilot "${common[@]}" --output "cand-$label" --steps "$steps" "$@"
    pilot "${common[@]}" --output "cand-$label" --verify
}
candidate a9-s500 500 --train-limit 9
candidate w-s500 500
candidate w-s2000 2000
candidate w-s6000 6000
mark 'comparing the settings on the validation frames'
"$python" -u scripts/candidate_table.py --reference a9-s500 --output candidates-summary.json \
    --candidate a9-s500=cand-a9-s500:500 --candidate w-s500=cand-w-s500:500 \
    --candidate w-s2000=cand-w-s2000:2000 --candidate w-s6000=cand-w-s6000:6000
sha256sum candidates-summary.json cand-*/metrics.json cand-*/verified.json \
    cand-*/segmenter.safetensors > outputs.sha256
mark 'candidates complete'
