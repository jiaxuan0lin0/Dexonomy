#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-tpl-c7-hold
#SBATCH --partition=debug
#SBATCH --nodelist=crane7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=UNLIMITED
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -uo pipefail

readonly repo=.
readonly launch_control="$repo/output/production/.crane7_templates_26_32_launch_v1"

mkdir -p "$repo/output/slurm_logs" "$repo/output/production"
cd "$repo" || {
  echo "cannot enter $repo; retaining allocation" >&2
  while true; do sleep 3600; done
}

echo "crane7 full allocation acquired: job=${SLURM_JOB_ID:-unknown} host=$(hostname)"
echo "Waiting for a compute-node-validated launch control; allocation will not self-release."

while true; do
  if [[ ! -L "$launch_control" && -f "$launch_control" ]]; then
    supervisor=
    expected_sha=
    IFS=' ' read -r supervisor expected_sha < "$launch_control" || true
    if [[ "$supervisor" == "$repo"/tools/* && "$expected_sha" =~ ^[0-9a-f]{64}$ && \
          ! -L "$supervisor" && -f "$supervisor" ]]; then
      actual_sha=$(sha256sum -- "$supervisor" | awk '{print $1}') || actual_sha=
      if [[ "$actual_sha" == "$expected_sha" ]]; then
        echo "Launching validated crane7 supervisor: $supervisor sha256=$actual_sha"
        bash "$supervisor"
        status=$?
        echo "crane7 supervisor returned status=$status; retaining allocation and retrying in 60s" >&2
        sleep 60
        continue
      fi
      echo "launch control SHA mismatch: expected=$expected_sha actual=$actual_sha; retaining allocation" >&2
    else
      echo "launch control is malformed or unsafe; retaining allocation" >&2
    fi
  fi
  sleep 5
done
