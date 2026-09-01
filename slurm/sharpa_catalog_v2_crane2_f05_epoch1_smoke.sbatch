#!/usr/bin/env bash
#SBATCH --job-name=dexonomy-catv2-smoke-f05
#SBATCH --partition=debug
#SBATCH --nodelist=crane2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --chdir=.
#SBATCH --output=output/slurm_logs/%x-%j.out
#SBATCH --error=output/slurm_logs/%x-%j.err

set -euo pipefail

readonly repo=.
readonly env_root=~/miniconda3/envs/dexonomy-gpu
readonly python_bin="$env_root/bin/python"
readonly dexrun_bin="$env_root/bin/dexrun"
readonly source_root="$repo/output/production/sharpa_dgn_full_e10_independent_r1/families/05_6_Prismatic_4_Finger"
readonly smoke_root="$repo/output/validation/catalog_v2_f05_epoch1_smoke_${SLURM_JOB_ID}"
readonly smoke_runner="$repo/tools/run_catalog_epoch1_smoke.py"
readonly bank_validator="$repo/tools/validate_template_catalog_full_bank.py"

export LC_ALL=C
export LANG=C
export CONDA_PREFIX="$env_root"
export PATH="$env_root/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PYTHONHOME PYTHONPATH

mkdir -p "$repo/output/validation" "$repo/output/slurm_logs"
cd "$repo"

[[ -x "$python_bin" && -x "$dexrun_bin" ]] || exit 2
[[ -f "$smoke_runner" && -f "$bank_validator" ]] || exit 2
[[ -f "$source_root/epochs/epoch_00/checkpoint.json" ]] || exit 2
"$python_bin" -c 'import json,sys; value=json.load(open(sys.argv[1])); assert value["status"] == "completed" and value["epoch"] == 0 and value["counts"]["published_templates_total"] == 95015' \
  "$source_root/epochs/epoch_00/checkpoint.json"
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader | awk 'END {print NR}') -eq 1 ]]
nvidia-smi --query-gpu=name --format=csv,noheader | awk 'index($0, "Quadro RTX 8000") == 0 {exit 1}'

echo "Starting real catalog-v2 Epoch 1 smoke at $(date --iso-8601=seconds)"
"$python_bin" "$smoke_runner" \
  --work-root "$smoke_root" \
  --source-family-root "$source_root" \
  --family 5 \
  --gpus 0 \
  --init-workers 24 \
  --eval-workers 24 \
  --processes-per-gpu 8 \
  --repo "$repo" \
  --dexrun "$dexrun_bin"

readonly catalog1="$smoke_root/template_catalog/catalogs/epoch-000001.json"
readonly evolved_total=$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["catalog1"]["total_record_count"])' "$smoke_root/catalog-epoch1-smoke-result.json")
"$python_bin" "$bank_validator" \
  --catalog "$catalog1" \
  --template-name 6_Prismatic_4_Finger \
  --expected-evolved "$evolved_total" \
  --repo "$repo" \
  --device cuda:0 \
  --verify-records 64

echo "Catalog-v2 real Epoch 1 smoke completed at $(date --iso-8601=seconds)"
