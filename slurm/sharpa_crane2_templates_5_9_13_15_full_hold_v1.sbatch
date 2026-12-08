#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-tpl-c2-hold
#SBATCH --partition=debug
#SBATCH --nodelist=crane2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=104
#SBATCH --gres=gpu:4
#SBATCH --mem=257000M
#SBATCH --exclusive
#SBATCH --time=UNLIMITED
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -uo pipefail

readonly repo=.
readonly supervisor="$repo/tools/run_sharpa_template_supervisor_crane2_oom_guard_v1.sh"
readonly auditor="$repo/tools/audit_sharpa_production_v5.py"
readonly expected_supervisor_sha=c020522ba6b35a9a7b92e8ed0c69c8770d02616ff5d269679df89457af6c3a7b
readonly expected_auditor_sha=788ad35e60873e155f47a83b98846e5122924c46bc7ebcdd0ebf768a94f46e6c

check_hash() {
  local path=$1 expected=$2 actual
  [[ -f "$path" && ! -L "$path" ]] || return 1
  actual=$(sha256sum -- "$path" | awk '{print $1}') || return 1
  [[ "$actual" == "$expected" ]] || {
    echo "crane2 persistent launcher pin mismatch: $path expected=$expected actual=$actual" >&2
    return 1
  }
}

mkdir -p "$repo/output/slurm_logs"
cd "$repo" || {
  echo "cannot enter $repo; retaining crane2 allocation" >&2
  while true; do sleep 3600; done
}

echo "crane2 full allocation acquired: job=${SLURM_JOB_ID:-unknown} host=$(hostname)"
echo "The allocation will survive supervisor success/failure until manual scancel."

while true; do
  if check_hash "$supervisor" "$expected_supervisor_sha" && \
     check_hash "$auditor" "$expected_auditor_sha"; then
    export DEXONOMY_V5_AUDITOR_SHA256="$expected_auditor_sha"
    bash "$supervisor"
    status=$?
    echo "crane2 supervisor returned status=$status; retaining allocation and retrying in 60s" >&2
  else
    echo "crane2 launcher validation failed; retaining allocation and retrying in 60s" >&2
  fi
  sleep 60
done
