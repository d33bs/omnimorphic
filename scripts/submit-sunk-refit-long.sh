#!/bin/bash
# Run from the SUNK login host after staging the reviewed payload.
set -euo pipefail
umask 077
mode=${1:?Pass preflight or submit}
run=${2:?Pass the private run directory}
account=${3:?Pass the approved account}
qos=${4:?Pass the approved QoS}
runtime=${5:?Pass the verified runtime directory}
prevbase=${6:?Pass the prior refit baselines directory}
segmenter=${7:?Pass the job 90 segmenter weights path}
steps=${8:?Pass the training step count}
[[ $# == 8 && $run == /* && $runtime == /* && $prevbase == /* && $segmenter == /* ]]
[[ $mode == preflight || $mode == submit ]]
[[ $account =~ ^[a-zA-Z0-9_-]+$ && $qos =~ ^[a-zA-Z0-9_-]+$ && $steps =~ ^[0-9]+$ ]]
[[ -z $(compgen -e SBATCH_ || true) ]]
name=${run##*/}
[[ $name =~ ^omni-refit-long-[a-zA-Z0-9_.-]+$ ]]
cd -- "$run"
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
# Long training cap bounds the run, not its queue wait.
args=(--partition=b300 "--account=$account" "--qos=$qos" --nodes=1-1
      --nodelist=b300-135-019,b300-137-137 --ntasks=1 --cpus-per-task=2 --gres=gpu:b300:1
      --mem=48G --time=06:00:00 --no-requeue
      "--job-name=$name" "--chdir=$run" "--output=$run/slurm-%j.log" --export=NONE
      --export=STEPS="$steps"
      "$run/scripts/sunk-refit-long.sh" "$run" "$runtime" "$prevbase" "$segmenter")
if [[ $mode == preflight ]]; then
    exec sbatch --test-only "${args[@]}"
fi
set -o noclobber
exec 3>job-id.txt
{
    printf 'UTC: %s\nHost: %s\nUser: %s\nCommand:' "$(date -u +%FT%TZ)" "$(hostname)" "$(id -un)"
    printf ' %q' sbatch --parsable "${args[@]}"; printf '\n'
} > submission.txt
sbatch --parsable "${args[@]}" >&3
exec 3>&-
[[ $(<job-id.txt) =~ ^[0-9]+(\;[a-zA-Z0-9_.-]+)?$ ]]
cat job-id.txt
