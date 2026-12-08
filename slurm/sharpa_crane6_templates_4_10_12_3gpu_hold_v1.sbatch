#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-tpl-c6-3g-hold
#SBATCH --partition=debug
#SBATCH --nodelist=crane6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:3
#SBATCH --mem=400000M
#SBATCH --time=UNLIMITED
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -uo pipefail

readonly repo=.
readonly supervisor="$repo/tools/run_sharpa_template_supervisor_crane6_3gpu_oom_guard_v1.sh"
readonly expected_supervisor_sha=b6c5c3b4e68c17aca997c98c9207bad755b1b4b2f8b0ac3db19ef6e746bc65e8

check_supervisor() {
  local actual
  [[ -f "$supervisor" && ! -L "$supervisor" ]] || return 1
  actual=$(sha256sum -- "$supervisor" | awk '{print $1}') || return 1
  [[ "$actual" == "$expected_supervisor_sha" ]] || {
    echo "crane6 3-GPU launcher pin mismatch: expected=$expected_supervisor_sha actual=$actual" >&2
    return 1
  }
}

mkdir -p "$repo/output/slurm_logs"
cd "$repo" || {
  echo "cannot enter $repo; retaining crane6 allocation" >&2
  while true; do sleep 3600; done
}

echo "crane6 3-GPU allocation acquired: job=${SLURM_JOB_ID:-unknown} host=$(hostname)"
echo "The allocation will survive supervisor failure/success until manual scancel."

while true; do
  if check_supervisor; then
    bash "$supervisor"
    status=$?
    if (( status == 0 )); then
      echo "crane6 templates reached the epoch-5 target; retaining allocation until manual scancel."
      while true; do sleep 3600; done
    fi
    echo "crane6 3-GPU supervisor returned status=$status; retaining allocation and retrying in 60s" >&2
  else
    echo "crane6 3-GPU supervisor validation failed; retaining allocation and retrying in 60s" >&2
  fi
  sleep 60
done
