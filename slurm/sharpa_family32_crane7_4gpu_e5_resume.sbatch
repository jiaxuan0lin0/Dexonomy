#!/usr/bin/env bash
#SBATCH --job-name=sharpa-f32-4gpu-e5-resume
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

set -euo pipefail

readonly repo=.
readonly env_root=~/miniconda3/envs/dexonomy-gpu
readonly campaign_root="$repo/output/production/sharpa_family32_crane7_4gpu_e5_v1"
readonly snapshot_root="$repo/output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b"
readonly auditor="$repo/tools/audit_sharpa_production_crane7_v1.py"
readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch_v5.py"
readonly shard_runner="$repo/tools/run_epoch_pipeline_family_shard_v5.py"
readonly multigpu_runner="$repo/tools/run_epoch_pipeline_family_shard_multigpu_v1.py"
readonly epoch_runner="$repo/tools/run_epoch_pipeline.py"
readonly mps_wrapper="$repo/tools/run_with_cuda_mps_multigpu_v1.sh"
readonly dexrun_bin="$env_root/bin/dexrun"
readonly python_bin="$env_root/bin/python"
readonly expected_auditor_sha=e2e71734e9aadcc0767e7cc6d4c6461be8e637dc79c43136a12e27049367e98b
readonly expected_dispatcher_sha=55064d7bdf8ce68231fe5930810ecc305169184ec8d6dce9767428fc022f3546
readonly expected_shard_sha=46f75bb3d143d282e3e4999ff17bfa563727cb62262b3a560ba7063ee92856a8
readonly expected_multigpu_runner_sha=1b4f665d27f364df0dc1a9f510665def3c3ef00a75db56c10f683e25f1d64450
readonly expected_runner_sha=40d63552c75b80cb44208a225eea357c4c3101851fced9bb61e0d3adff7cdf10
readonly expected_mps_sha=0145d949b0caed5520664e4abb63ad04f7d71d09e331623a86a1ee0c9124effb
readonly expected_dexrun_sha=564f3f89d696a6142c3b22d78634419e886ab6bd2d57af668e46dc87f74ca759

export LC_ALL=C LANG=C
export CONDA_PREFIX="$env_root"
export PATH="$env_root/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=11520M
export PYTHONPATH="$snapshot_root"
export DEXONOMY_V5_AUDITOR_PATH="$auditor"
export DEXONOMY_V5_AUDITOR_SHA256="$expected_auditor_sha"
export DEXONOMY_V5_PROFILE=crane7
export DEXONOMY_V5_SNAPSHOT_ROOT="$snapshot_root"
unset PYTHONHOME

check_hash() {
  local path=$1 expected=$2 actual
  [[ -f "$path" && ! -L "$path" ]] || return 1
  actual=$(sha256sum -- "$path") || return 1
  [[ "${actual%% *}" == "$expected" ]]
}

preflight() {
  [[ $(hostname -s) == crane7 && ${SLURM_CPUS_PER_TASK:-0} == 128 ]] || return 1
  [[ $("$python_bin" -c 'import os; print(len(os.sched_getaffinity(0)))') == 128 ]] || return 1
  [[ $("$python_bin" -c 'import os; print(len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")))') == 4 ]] || return 1
  check_hash "$auditor" "$expected_auditor_sha" || return 1
  check_hash "$dispatcher" "$expected_dispatcher_sha" || return 1
  check_hash "$shard_runner" "$expected_shard_sha" || return 1
  check_hash "$multigpu_runner" "$expected_multigpu_runner_sha" || return 1
  check_hash "$epoch_runner" "$expected_runner_sha" || return 1
  check_hash "$mps_wrapper" "$expected_mps_sha" || return 1
  check_hash "$dexrun_bin" "$expected_dexrun_sha" || return 1
  "$python_bin" "$auditor" --profile crane7 --snapshot-root "$snapshot_root" >/dev/null
  "$python_bin" -c 'import torch; assert torch.cuda.device_count() == 4'
}

completed() {
  "$python_bin" - "$campaign_root/families/32_33_Inferior_Pincer" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for epoch in range(5):
    path = root / "epochs" / f"epoch_{epoch:02d}" / "checkpoint.json"
    if not path.is_file() or json.loads(path.read_text()).get("status") != "completed":
        raise SystemExit(1)
raise SystemExit(0)
PY
}

cd "$repo"
mkdir -p "$repo/output/slurm_logs"
if ! preflight; then
  echo "Sharpa family 32 four-GPU preflight failed" >&2
  exit 2
fi

for attempt in 1 2 3; do
  if completed; then
    echo "Sharpa family 32 completed five epochs in $campaign_root"
    exit 0
  fi
  echo "Resuming Sharpa family 32 four-GPU attempt $attempt at $(date --iso-8601=seconds)"
  if flock -n "$campaign_root/.whole-family-locks/family_32.lock" "$python_bin" "$multigpu_runner" \
      --families 32 \
      --campaign-root "$campaign_root" \
      --run-root "$campaign_root/families/32_33_Inferior_Pincer" \
      --resume \
      --n-cfg 0 \
      --gpus 0,1,2,3 \
      --stage-mode barrier_all_gpus \
      --repo "$repo" \
      --dexrun "$dexrun_bin" \
      --init-workers 28 \
      --eval-workers 28 \
      --processes-per-grasp-gpu 12 \
      --epoch-limit 5; then
    if completed; then
      echo "Sharpa family 32 completed five epochs in $campaign_root"
      exit 0
    fi
  fi
  echo "Attempt $attempt did not complete; retaining committed epochs" >&2
  if [[ $attempt != 3 ]]; then sleep 300; fi
done

echo "Sharpa family 32 stopped after three unsuccessful attempts" >&2
exit 1
