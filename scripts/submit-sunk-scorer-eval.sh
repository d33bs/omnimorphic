#!/bin/bash
# Run from the SUNK login host after staging the reviewed payload.
set -euo pipefail
umask 077
mode=${1:?Pass preflight or submit}
run=${2:?Pass the private run directory}
account=${3:?Pass the approved account}
qos=${4:?Pass the approved QoS}
runtime=${5:?Pass the verified runtime directory}
baselines_run=${6:?Pass the run directory that holds the baselines}
weights=${7:?Pass the scorer weights path}
frames=${8:?Pass the frame list the baselines were built from}
segmenter=${9:?Pass the job 90 segmenter weights path}
walltime=${10:?Pass the wall-time cap, HH:MM:SS}
memory=${11:?Pass the memory request, for example 96G}
[[ $# == 11 && $run == /* && $runtime == /* && $baselines_run == /* ]]
[[ $weights == /* && $frames == /* && $segmenter == /* ]]
[[ $mode == preflight || $mode == submit ]]
[[ $account =~ ^[a-zA-Z0-9_-]+$ && $qos =~ ^[a-zA-Z0-9_-]+$ ]]
[[ $walltime =~ ^[0-9]{2}:[0-9]{2}:[0-9]{2}$ && $memory =~ ^[0-9]+G$ ]] || {
    printf 'Wall time must look like 08:00:00 and memory like 96G.\n' >&2
    exit 1
}
[[ -z $(compgen -e SBATCH_ || true) ]]
name=${run##*/}
[[ $name =~ ^omni-scorer-eval-[a-zA-Z0-9_.-]+$ ]]
cd -- "$run"
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
# The final read-back needs these files. Check them now, not after hours of compute.
for needed in "$weights" "$frames" "$segmenter" \
    "$baselines_run/baselines/prediction.json" \
    "$baselines_run/baselines/scorer-eval.json" \
    "$baselines_run/baselines/baselines.sha256"; do
    [[ -s $needed ]] || { printf 'Missing input: %s\n' "$needed" >&2; exit 1; }
done
# Benchmark only; the cap bounds the run, not its queue wait.
args=(--partition=b300 "--account=$account" "--qos=$qos" --nodes=1-1
      --nodelist=b300-135-019,b300-137-137 --ntasks=1 --cpus-per-task=2 --gres=gpu:b300:1
      "--mem=$memory" "--time=$walltime" --no-requeue
      "--job-name=$name" "--chdir=$run" "--output=$run/slurm-%j.log" --export=NONE
      "$run/scripts/sunk-scorer-eval.sh" "$run" "$runtime" "$baselines_run/baselines"
      "$weights" "$frames" "$segmenter")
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
