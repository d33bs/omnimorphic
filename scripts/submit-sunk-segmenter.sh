#!/bin/bash
# Run from the SUNK login host after staging the reviewed payload.
set -euo pipefail
umask 077
mode=${1:?Pass preflight or submit}
run=${2:?Pass the private run directory}
account=${3:?Pass the approved account}
qos=${4:?Pass the approved QoS}
runtime=${5:?Pass the verified runtime directory}
staged=${6:?Pass the prior run data directory}
[[ $# == 6 && $run == /* && $runtime == /* && $staged == /* ]]
[[ $mode == preflight || $mode == submit ]]
[[ $account =~ ^[a-zA-Z0-9_-]+$ && $qos =~ ^[a-zA-Z0-9_-]+$ ]]
[[ -z $(compgen -e SBATCH_ || true) ]]
name=${run##*/}
[[ $name =~ ^omni-segmenter-[a-zA-Z0-9_.-]+$ ]]
cd -- "$run"
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
# Ask Slurm for one node from the two approved hosts. Wall time caps the job,
# not its queue wait, so the normal fair-share policy can decide when it starts.
args=(--partition=b300 "--account=$account" "--qos=$qos" --nodes=1-1
      --nodelist=b300-135-019,b300-137-137 --ntasks=1 --cpus-per-task=2 --gres=gpu:b300:1
      --mem=48G --time=00:30:00 --no-requeue
      "--job-name=$name" "--chdir=$run" "--output=$run/slurm-%j.log" --export=NONE
      "$run/scripts/sunk-segmenter.sh" "$run" "$runtime" "$staged")
if [[ $mode == preflight ]]; then
    exec sbatch --test-only "${args[@]}"
fi
set -o noclobber
exec 3>job-id.txt
{
    printf 'UTC: %s\nHost: %s\nUser: %s\n' "$(date -u +%FT%TZ)" "$(hostname)" "$(id -un)"
    printf 'Command:'; printf ' %q' sbatch --parsable "${args[@]}"; printf '\n'
} > submission.txt
sbatch --parsable "${args[@]}" >&3
exec 3>&-
[[ $(<job-id.txt) =~ ^[0-9]+(\;[a-zA-Z0-9_.-]+)?$ ]]
cat job-id.txt
