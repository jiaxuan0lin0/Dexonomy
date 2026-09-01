#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-tpl-c0-v5-nfs
#SBATCH --partition=debug
#SBATCH --nodelist=crane0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=104
#SBATCH --gres=gpu:8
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
readonly wrapper="$repo/tools/run_sharpa_template_supervisor_v5_crane0_nfs_timeout_wrapper.sh"
readonly auditor="$repo/tools/audit_sharpa_production_v5_crane0_nfs_timeout_wrapper.py"
readonly expected_wrapper_sha=c7814d0843fc18de0dd027e7b2a86a83f90318677e22d3d77d8643106cd0b750
readonly expected_auditor_sha=90c88f7f23938d2dd344e1b6d1ced8f3d9be3bcff6ad29b03bdacf2f6994a8a3

check_hash() {
  local path=$1 expected=$2 actual
  [[ -f "$path" && ! -L "$path" ]] || return 1
  actual=$(sha256sum -- "$path" | awk '{print $1}') || return 1
  [[ "$actual" == "$expected" ]] || {
    echo "v5 timeout-only launcher pin mismatch: $path expected=$expected actual=$actual" >&2
    return 1
  }
}
check_hash "$wrapper" "$expected_wrapper_sha"
check_hash "$auditor" "$expected_auditor_sha"
export DEXONOMY_V5_AUDITOR_SHA256="$expected_auditor_sha"
exec bash "$wrapper" crane0
