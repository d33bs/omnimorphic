#!/bin/bash
# Run from the SUNK login host after staging the reviewed payload.
set -euo pipefail
umask 077
mode=${1:?Pass preflight or submit}
run=${2:?Pass the private run directory}
account=${3:?Pass the approved account}
qos=${4:?Pass the approved QoS}
runtime=${5:?Pass the verified runtime directory}
staged=${6:?Pass the staged training-frame data directory}
prevrun=${7:?Pass the run directory that holds the earlier baselines}
segmenter=${8:?Pass the job 90 segmenter weights path}
weights=${9:?Pass the scorer weights path}
[[ $# == 9 && $run == /* && $runtime == /* && $staged == /* && $prevrun == /* ]]
[[ $segmenter == /* && $weights == /* ]]
[[ $mode == preflight || $mode == submit ]]
[[ $account =~ ^[a-zA-Z0-9_-]+$ && $qos =~ ^[a-zA-Z0-9_-]+$ ]]
[[ -z $(compgen -e SBATCH_ || true) ]]
name=${run##*/}
[[ $name =~ ^omni-extend-[a-zA-Z0-9_.-]+$ ]]
cd -- "$run"
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
fetched="$(dirname -- "$(dirname -- "$segmenter")")/data"
# Check every input the job needs now, not after the allocation starts.
for needed in "$segmenter" "$weights" "$prevrun/staged-input.sha256" \
    "$prevrun/baselines/baselines.sha256"; do
    [[ -s $needed ]] || { printf 'Missing input: %s\n' "$needed" >&2; exit 1; }
done
[[ -d $staged ]] || { printf 'Missing directory: %s\n' "$staged" >&2; exit 1; }
compgen -G "$fetched/*.image.npy" >/dev/null || {
    printf 'No fetched frames in: %s\n' "$fetched" >&2; exit 1; }
# Fetch, predict and a short timed check. The cap bounds the run, not its queue wait.
args=(--partition=b300 "--account=$account" "--qos=$qos" --nodes=1-1
      --nodelist=b300-135-019,b300-137-137 --ntasks=1 --cpus-per-task=2 --gres=gpu:b300:1
      --mem=96G --time=02:00:00 --no-requeue
      "--job-name=$name" "--chdir=$run" "--output=$run/slurm-%j.log" --export=NONE
      "$run/scripts/sunk-extend.sh" "$run" "$runtime" "$staged" "$prevrun" "$segmenter"
      "$weights")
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
