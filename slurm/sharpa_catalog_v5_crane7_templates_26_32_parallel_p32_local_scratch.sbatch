#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-tpl-c7-local
#SBATCH --partition=debug
#SBATCH --nodelist=crane7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=UNLIMITED
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail
readonly repo=.
readonly supervisor="$repo/tools/run_sharpa_template_supervisor_crane7_v1.sh"
readonly auditor="$repo/tools/audit_sharpa_production_crane7_v1.py"
readonly expected_supervisor_sha=4592da5787052381217748fe59688f8091040234472257b7f14e613f68c4501c
readonly expected_auditor_sha=e2e71734e9aadcc0767e7cc6d4c6461be8e637dc79c43136a12e27049367e98b

check_hash() {
  local path=$1 expected=$2 actual
  [[ -f "$path" && ! -L "$path" ]] || return 1
  actual=$(sha256sum -- "$path" | awk '{print $1}') || return 1
  [[ "$actual" == "$expected" ]] || {
    echo "crane7 launcher pin mismatch: $path expected=$expected actual=$actual" >&2
    return 1
  }
}

check_hash "$supervisor" "$expected_supervisor_sha"
check_hash "$auditor" "$expected_auditor_sha"
exec bash "$supervisor"
