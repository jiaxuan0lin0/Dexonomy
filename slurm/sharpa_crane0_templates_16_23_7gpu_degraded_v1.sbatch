#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-tpl-c0-7g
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
readonly env_root=~/miniconda3/envs/dexonomy-gpu
readonly python_bin="$env_root/bin/python"
readonly dexrun_bin="$env_root/bin/dexrun"
readonly auditor="$repo/tools/audit_sharpa_production_v5.py"
readonly dispatcher="$repo/tools/run_epoch_pipeline_family_dispatch_v5.py"
readonly queue_runner="$repo/tools/run_template_parallel_queue.py"
readonly mps_wrapper="$repo/tools/run_with_cuda_mps_v4.sh"
readonly nvidia_smi_adapter="$repo/tools/crane0_degraded_bin/nvidia-smi"
readonly smoke="$repo/output/optimization/production_resume_validation/mps_spawn_cuda_warp_smoke.py"
readonly campaign_root="$repo/output/production/sharpa_dgn_full_e10_catalog_v3_onegpu"
readonly bootstrap_campaign="$repo/output/production/sharpa_dgn_full_e10_independent_r1"
readonly snapshot_root="$repo/output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b"
readonly auditor_sha=788ad35e60873e155f47a83b98846e5122924c46bc7ebcdd0ebf768a94f46e6c
readonly nvidia_smi_adapter_sha=10e0cb48f15462f58ae936730e087acde671bb473b6c4a818aa52a9e55d19313
readonly allocated_gpus=${CUDA_VISIBLE_DEVICES:-}

[[ $(hostname -s) == crane0 ]] || { echo "degraded launcher is crane0-only" >&2; exit 64; }
[[ $allocated_gpus == 0,1,2,3,4,5,6,7 ]] || {
  echo "unexpected crane0 GPU allocation: $allocated_gpus" >&2
  exit 64
}
[[ $(sha256sum -- "$auditor" | awk '{print $1}') == "$auditor_sha" ]] || {
  echo "v5 auditor pin mismatch" >&2
  exit 64
}
[[ $(sha256sum -- "$nvidia_smi_adapter" | awk '{print $1}') == "$nvidia_smi_adapter_sha" ]] || {
  echo "degraded nvidia-smi adapter pin mismatch" >&2
  exit 64
}

export LC_ALL=C
export LANG=C
export CONDA_PREFIX="$env_root"
export PATH="$repo/tools/crane0_degraded_bin:$env_root/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export DEXONOMY_V5_AUDITOR_PATH="$auditor"
export DEXONOMY_V5_AUDITOR_SHA256="$auditor_sha"
export DEXONOMY_V5_PROFILE=crane0
export DEXONOMY_V5_SNAPSHOT_ROOT="$snapshot_root"
export PYTHONPATH="$snapshot_root"
unset PYTHONHOME

# crane0 GPU at PCI 1e:00.0 is currently unavailable after the node reboot.
# UUIDs remain stable when CUDA compacts ordinal numbering around a failed GPU.
export CUDA_VISIBLE_DEVICES=GPU-23d04112-12b4-ec77-d3a5-5837c473edcc,GPU-16679b48-e34a-de26-54f2-ac2dd2523c2a,GPU-3918fdfa-a4e0-e13d-9685-ff1244c0eec8,GPU-fcc362a9-9ec7-2e2a-9d64-23ea54e22756,GPU-8db4da5e-b945-3285-ab01-b427be3073ae,GPU-1e2fe626-b9b2-1c84-be67-01b2cbcb304d,GPU-3f5370da-c2a2-76c5-02c5-993b0bf57b43

"$python_bin" "$auditor" --profile crane0 --snapshot-root "$snapshot_root"
"$python_bin" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 7; print("degraded CUDA preflight:", [torch.cuda.get_device_name(i) for i in range(7)])'

IFS=',' read -r -a gpu_ids <<<"$CUDA_VISIBLE_DEVICES"
for gpu_id in "${gpu_ids[@]}"; do
  echo "degraded Torch/Warp/MPS smoke: physical GPU $gpu_id"
  timeout --signal=TERM 180s env \
    CUDA_VISIBLE_DEVICES="$gpu_id" \
    GPU_DEVICE_ORDINAL="$gpu_id" \
    PYTHONPATH="$snapshot_root" \
    "$mps_wrapper" "$python_bin" "$smoke"
done

exec "$python_bin" "$queue_runner" \
  --templates 16-23 \
  --slots 7 \
  --cpus-per-template 13 \
  --mem-per-template-mb 32000 \
  --campaign-root "$campaign_root" \
  --bootstrap-campaign-root "$bootstrap_campaign" \
  --repo "$repo" \
  --python "$python_bin" \
  --dispatcher "$dispatcher" \
  --dexrun "$dexrun_bin" \
  --init-workers 12 \
  --eval-workers 12 \
  --processes-per-grasp-gpu 12 \
  --epoch-limit 5 \
  --launch-preflight-auditor "$auditor" \
  --launch-preflight-auditor-sha256 "$auditor_sha" \
  --launch-preflight-profile crane0 \
  --launch-preflight-snapshot-root "$snapshot_root" \
  --retry-seconds 60 \
  --max-attempts 1
