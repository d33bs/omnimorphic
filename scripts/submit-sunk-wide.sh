#!/bin/bash
# Run from the SUNK login host after staging the reviewed payload.
# Usage: submit-sunk-wide.sh MODE RUN ACCOUNT QOS RUNTIME WALLTIME MEMORY SCRIPT [ARG...]
set -euo pipefail
umask 077
fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $# -ge 8 ]] || fail 'Pass: mode run account qos runtime walltime memory script [args]'
mode=$1
run=$2
account=$3
qos=$4
runtime=$5
walltime=$6
memory=$7
script=$8
shift 8
[[ $mode == preflight || $mode == submit ]] || fail 'Mode must be preflight or submit.'
[[ $run == /* && $runtime == /* ]] || fail 'Run and runtime paths must be absolute.'
[[ $account =~ ^[a-zA-Z0-9_-]+$ && $qos =~ ^[a-zA-Z0-9_-]+$ ]] || fail 'Bad account or QoS.'
[[ $walltime =~ ^[0-9]{2}:[0-9]{2}:[0-9]{2}$ && $memory =~ ^[0-9]+G$ ]] ||
    fail 'Wall time must look like 02:00:00 and memory like 96G.'
[[ $script =~ ^sunk-wide-[a-z0-9-]+\.sh$ ]] || fail 'Script must be one of the sunk-wide-*.sh jobs.'
for arg in "$@"; do
    [[ $arg =~ ^[A-Za-z0-9_./=:-]+$ ]] || fail "Unsafe job argument: $arg"
done
[[ -z $(compgen -e SBATCH_ || true) ]] || fail 'Unset SBATCH_* variables first.'
name=${run##*/}
[[ $name =~ ^omni-wide-[a-zA-Z0-9_.-]+$ ]] || fail 'Run directory must be named omni-wide-*.'
cd -- "$run"
sha256sum -c payload.sha256
cmp compute-uv.lock "$runtime/uv.lock"
[[ -f scripts/$script ]] || fail "Missing script: scripts/$script"
# The cap bounds the run, not its queue wait.
args=(--partition=b300 "--account=$account" "--qos=$qos" --nodes=1-1
      --nodelist=b300-135-019,b300-137-137 --ntasks=1 --cpus-per-task=2 --gres=gpu:b300:1
      "--mem=$memory" "--time=$walltime" --no-requeue
      "--job-name=$name" "--chdir=$run" "--output=$run/slurm-%j.log" --export=NONE
      "$run/scripts/$script" "$run" "$runtime" "$@")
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
[[ $(<job-id.txt) =~ ^[0-9]+(\;[a-zA-Z0-9_.-]+)?$ ]] || fail 'Unexpected job id response.'
cat job-id.txt
