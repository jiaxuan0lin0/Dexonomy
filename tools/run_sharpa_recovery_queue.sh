#!/usr/bin/env bash
# Resume a bounded template set with the original scientific configuration.
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: $0 PROFILE TEMPLATES" >&2; exit 64; }
readonly profile=$1 templates=$2
audit_profile=$profile
readonly repo=.
readonly env_root=~/miniconda3/envs/dexonomy-gpu
readonly snapshot=$repo/output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b
auditor=$repo/tools/audit_sharpa_production_v5.py
auditor_sha=788ad35e60873e155f47a83b98846e5122924c46bc7ebcdd0ebf768a94f46e6c
case "$profile" in
  crane0) cpus=13; memory=32000; init_workers=12; eval_workers=12; grasp_workers=12; mps_limit=0=1536M ;;
  crane2) cpus=26; memory=64000; init_workers=24; eval_workers=24; grasp_workers=16; mps_limit=0=2560M ;;
  crane6) cpus=15; memory=133000; init_workers=14; eval_workers=14; grasp_workers=12; mps_limit=0=6272M ;;
  crane6_on_crane0)
    [[ $(hostname -s) == crane0 ]] || { echo "migration profile requires crane0" >&2; exit 64; }
    # Keep the saved worker configuration; adapt only resource reservations
    # and the per-client memory ceiling to the smaller A5000 GPUs.
    audit_profile=crane6
    cpus=15; memory=56000; init_workers=14; eval_workers=14; grasp_workers=12; mps_limit=0=1536M
    ;;
  crane7)
    cpus=32; memory=190000; init_workers=28; eval_workers=28; grasp_workers=12; mps_limit=0=11520M
    auditor=$repo/tools/audit_sharpa_production_crane7_v1.py
    auditor_sha=e2e71734e9aadcc0767e7cc6d4c6461be8e637dc79c43136a12e27049367e98b
    ;;
  *) echo "unknown recovery profile: $profile" >&2; exit 64 ;;
esac
actual=$(sha256sum "$auditor")
[[ ${actual%% *} == "$auditor_sha" ]]
export PATH=$env_root/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export CONDA_PREFIX=$env_root
export PYTHONPATH=$snapshot
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=$mps_limit
export DEXONOMY_V5_AUDITOR_PATH=$auditor DEXONOMY_V5_AUDITOR_SHA256=$auditor_sha
export DEXONOMY_V5_PROFILE=$audit_profile DEXONOMY_V5_SNAPSHOT_ROOT=$snapshot
unset PYTHONHOME
cd "$repo"
IFS=',' read -r -a gpu_ids <<< "${CUDA_VISIBLE_DEVICES:?Slurm GPU allocation is required}"
slots=${#gpu_ids[@]}
"$env_root/bin/python" "$auditor" --profile "$audit_profile" --snapshot-root "$snapshot"
"$env_root/bin/python" -c 'import os, torch; expected=len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")); assert torch.cuda.device_count()==expected; print("Recovery CUDA devices:", [torch.cuda.get_device_name(i) for i in range(expected)], flush=True)'
for gpu_id in "${gpu_ids[@]}"; do
  timeout -k 10 180 env CUDA_VISIBLE_DEVICES="$gpu_id" GPU_DEVICE_ORDINAL="$gpu_id" \
    "$repo/tools/run_with_cuda_mps_v4.sh" "$env_root/bin/python" \
    "$repo/output/optimization/production_resume_validation/mps_spawn_cuda_warp_smoke.py"
done
echo "Recovery queue: profile=$profile templates=$templates slots=$slots target=5"
exec "$env_root/bin/python" "$repo/tools/run_template_parallel_queue.py" \
  --templates "$templates" --slots "$slots" --cpus-per-template "$cpus" --mem-per-template-mb "$memory" \
  --campaign-root "$repo/output/production/sharpa_dgn_full_e10_catalog_v3_onegpu" \
  --bootstrap-campaign-root "$repo/output/production/sharpa_dgn_full_e10_independent_r1" \
  --repo "$repo" --python "$env_root/bin/python" \
  --dispatcher "$repo/tools/run_epoch_pipeline_family_dispatch_v5.py" --dexrun "$env_root/bin/dexrun" \
  --init-workers "$init_workers" --eval-workers "$eval_workers" --processes-per-grasp-gpu "$grasp_workers" \
  --epoch-limit 5 --max-attempts 1 \
  --launch-preflight-auditor "$auditor" --launch-preflight-auditor-sha256 "$auditor_sha" \
  --launch-preflight-profile "$audit_profile" --launch-preflight-snapshot-root "$snapshot"
