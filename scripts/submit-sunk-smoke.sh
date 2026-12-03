#!/bin/bash
# Run from the SUNK login host after staging the exact payload.
set -euo pipefail
umask 077
mode=${1:?Pass preflight or submit}
run=${2:?Pass the absolute staged run directory}
account=${3:?Pass the approved account}
qos=${4:?Pass the approved QoS}
[[ $# == 4 && $run == /* && $account =~ ^[a-zA-Z0-9_-]+$ && $qos =~ ^[a-zA-Z0-9_-]+$ ]]
[[ $mode == preflight || $mode == submit ]]
[[ -z $(compgen -e SBATCH_ || true) ]] || { printf 'Unset SBATCH_* overrides\n' >&2; exit 1; }
cd -- "$run"
sha256sum -c source.sha256
name=${run##*/}
[[ $name =~ ^omni-smoke-[a-zA-Z0-9_-]+$ ]]
args=(--partition=b300 "--account=$account" "--qos=$qos" --nodes=1
      --nodelist=b300-135-019 --ntasks=1 --cpus-per-task=2 --gres=gpu:b300:1
      --mem=8G --time=00:10:00 --no-requeue --deadline=now+25minutes
      "--job-name=$name" "--output=$run/slurm-%j.log" --export=NONE
      "$run/scripts/sunk-smoke.sh" "$run")
if [[ $mode == preflight ]]; then
    exec sbatch --test-only "${args[@]}"
fi
# Guard before contacting Slurm. Preserve an empty ledger if submission is uncertain.
set -o noclobber
exec 3>job-id.txt
{
    printf 'UTC: %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
    printf 'Host: %s\nUser: %s\n' "$(hostname)" "$(id -un)"
    printf 'Command:'; printf ' %q' sbatch --parsable "${args[@]}"; printf '\n'
} > submission.txt
sbatch --parsable "${args[@]}" >&3
exec 3>&-
[[ $(<job-id.txt) =~ ^[0-9]+(\;[a-zA-Z0-9_.-]+)?$ ]]
cat job-id.txt
