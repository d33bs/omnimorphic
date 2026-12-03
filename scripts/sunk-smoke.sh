#!/bin/bash
# Body only. Submit using scripts/submit-sunk-smoke.sh; never run on login.
set -euo pipefail
[[ ${SLURM_JOB_ID:-} && ${SLURMD_NODENAME:-} == b300-135-019 ]] || {
    printf 'Refusing to run outside a Slurm allocation on b300-135-019\n' >&2
    exit 1
}
umask 077
run=${1:?Pass the absolute staged run directory}
[[ $run == /* ]]
cd -- "$run"
sha256sum -c source.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export UV_CACHE_DIR="$run/cache" UV_PYTHON_DOWNLOADS=never
OMNIMORPHIC_SOURCE_REVISION="$(<source-revision.txt)"
export OMNIMORPHIC_SOURCE_REVISION
export PYTHONPATH="$run/src"
# Keep dependencies isolated from shared and system Python environments.
./uv sync --frozen --no-dev --no-install-project --extra learning --python /usr/bin/python3
nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u
.venv/bin/python -u -m omnimorphic.cli demo --device cuda --learned --output example
