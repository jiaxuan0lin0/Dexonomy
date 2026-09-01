#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-tpl-c2-v5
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

set -euo pipefail
readonly repo=.
readonly common="$repo/tools/run_sharpa_template_supervisor_v5.sh"
readonly auditor="$repo/tools/audit_sharpa_production_v5.py"
readonly expected_common_sha=177a1132a835f9cd3e0db7ab5c2c7792d14c175657919a15e213e26e4e4d3e2c
readonly expected_auditor_sha=f673361224469ede95fefaaa7860984d49f33f3a95e962ea4e61f8185d22f742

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
exec bash "$common" crane2
