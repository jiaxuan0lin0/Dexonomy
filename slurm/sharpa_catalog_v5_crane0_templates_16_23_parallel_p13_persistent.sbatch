#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-tpl-c0-v5
#SBATCH --partition=debug
#SBATCH --nodelist=crane0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=104
#SBATCH --gres=gpu:8
#SBATCH --mem=257000M
#SBATCH --exclusive
#SBATCH --time=UNLIMITED
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail
readonly repo=.
readonly common="$repo/tools/run_sharpa_template_supervisor_v5.sh"
readonly auditor="$repo/tools/audit_sharpa_production_v5.py"
readonly expected_common_sha=a3022fcd645138487931b78d86552ceea74b355e92c28e9eba1beb861a5e7504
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
check_hash "$common" "$expected_common_sha"
check_hash "$auditor" "$expected_auditor_sha"
export DEXONOMY_V5_AUDITOR_SHA256="$expected_auditor_sha"
exec bash "$common" crane0
