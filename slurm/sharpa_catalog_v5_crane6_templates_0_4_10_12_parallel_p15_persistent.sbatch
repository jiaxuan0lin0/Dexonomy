#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-tpl-c6-v5
#SBATCH --partition=debug
#SBATCH --nodelist=crane6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:4
#SBATCH --mem=535398M
#SBATCH --time=UNLIMITED
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail
readonly repo=.
readonly supervisor="$repo/tools/run_sharpa_template_supervisor_crane6_oom_guard_v1.sh"
readonly auditor="$repo/tools/audit_sharpa_production_v5.py"
readonly expected_supervisor_sha=bb5c1201581d89ee4e54651be4af4b8c7aafb728872b574db75c7b98993cfc94
readonly expected_auditor_sha=788ad35e60873e155f47a83b98846e5122924c46bc7ebcdd0ebf768a94f46e6c

check_hash() {
  local path=$1 expected=$2 actual
  [[ -f "$path" && ! -L "$path" ]] || return 1
  actual=$(sha256sum -- "$path" | awk '{print $1}') || return 1
  [[ "$actual" == "$expected" ]] || {
    echo "v5 launcher pin mismatch: $path expected=$expected actual=$actual" >&2
    return 1
  }
}
check_hash "$supervisor" "$expected_supervisor_sha"
check_hash "$auditor" "$expected_auditor_sha"
export DEXONOMY_V5_AUDITOR_SHA256="$expected_auditor_sha"
# Keep four CPUs outside the four 15-CPU family lanes for the batch
# supervisor and storage orchestration while reserving 64 CPUs from Slurm.
exec srun --ntasks=1 --cpus-per-task=60 --gres=gpu:4 --mem=535398M \
  bash "$supervisor"
