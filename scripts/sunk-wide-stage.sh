#!/bin/bash
# One bounded allocation: fetch the extra training frames, gather every frame into
# one directory, and time a tiny training run on the full set before any long run.
set -euo pipefail
umask 077
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    printf 'The wide stage must run inside a Slurm allocation.\n' >&2
    exit 1
fi
case ${SLURMD_NODENAME:-} in
    b300-135-019|b300-137-137) ;;
    *) printf 'The wide stage must run on an approved B300 node.\n' >&2; exit 1 ;;
esac
[[ $# == 5 ]]
cd -- "$1"
runtime=$2
staged=$3
segdata=$4
extdata=$5
python="$runtime/.venv/bin/python"
[[ -x "$python" && -d "$staged" && -d "$segdata" && -d "$extdata" ]]
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src"
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"; }
mark 'fetching the extra training and validation frames'
for manifest in docs/segmenter-train-fetch-*.json; do
    mark "fetching $manifest"
    "$python" -u scripts/fetch_segmenter_inputs.py --manifest "$manifest" \
        --output data-new --staged "$staged" \
        --receipt "input-receipt-$(basename "$manifest" .json).json"
done
mark 'gathering every frame into one directory'
"$python" -u scripts/link_frames.py --manifest docs/segmenter-pilot-inputs-wide.json \
    --source data-new --source "$segdata" --source "$extdata" --source "$staged" \
    --output data-all
du -sh data-new
df -h . | tail -1
mark 'timed smoke: 20 training steps on every training frame, one validation frame'
smoke=(--manifest docs/segmenter-pilot-inputs-wide-selection.json --data data-all
       --output smoke --only M3_006)
"$python" -u scripts/segmenter_pilot.py "${smoke[@]}" --device cuda --steps 20 \
    --patch 24 96 96 --batch-size 2 --width 8 --seed 0
mark 'read-back of the smoke run'
"$python" -u scripts/segmenter_pilot.py "${smoke[@]}" --verify
sha256sum input-receipt-*.json smoke/metrics.json smoke/verified.json > outputs.sha256
mark 'stage complete'
