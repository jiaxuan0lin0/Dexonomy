#!/usr/bin/env bash
# Build the RL training dataset on a compute node, check it and pack it.
#
#   srun --overlap --jobid=<job on crane7> -w crane7 -c 96 \
#       tools/dataset/run_training_export.sh output/datasets/sharpa_functional_grasp [shard ...]
#
# Run it on crane7: the check loads Newton from the RL repo's .venv, which needs
# glibc >= 2.32.  Inputs come from the node-local asset copy (staged from
# output/node_cache if missing) and the USD files are written node-locally and
# packed into <out>/usd.tar, so NFS sees a few large files instead of thousands
# of small ones.  Intermediate files go to <out>_build, which afterwards keeps
# only index.json (provenance) and check_report.json; <out> gets the training
# layout of pack_training_dataset.py.  Environment: WORKERS (default: all CPUs of the step),
# SKIP_GRASPS=1 to keep existing shard files, GRASPS_PER_OBJECT, NEWTON_OBJECTS.
set -euo pipefail

REPO=.
CAMPAIGN=$REPO/output/production/sharpa_dgn_full_e10_catalog_v3_onegpu
DEX_PY=~/miniconda3/envs/dexonomy-gpu/bin/python
RL_PY=../functional_grasping_newton/.venv/bin/python

OUT=$(realpath -m "$1")
BUILD=${OUT}_build
shift
SHARD_ARGS=()
if [ $# -gt 0 ]; then
    SHARD_ARGS=(--shards "$@")
fi
WORKERS=${WORKERS:-$(nproc)}

# node-local inputs
source "$REPO/output/node_cache/current.env"
NODE_DIR=/tmp/dexonomy-node-$(id -u)
ASSETS=$NODE_DIR/${assets_archive%.tar.zst}/root
if [ ! -d "$ASSETS/assets/object/DGN_5k/processed_data" ]; then
    echo "staging $assets_archive to $NODE_DIR"
    rm -rf "$ASSETS.partial"
    mkdir -p "$ASSETS.partial"
    tar -I zstd -xf "$REPO/output/node_cache/$assets_archive" -C "$ASSETS.partial"
    mv "$ASSETS.partial" "$ASSETS"
fi
OBJECTS=$ASSETS/assets/object/DGN_5k/processed_data
HAND_XML=$ASSETS/assets/hand/sharpa/right.xml

WORK=/tmp/dexonomy-export-$(id -u)/$(basename "$OUT")
rm -rf "$WORK/usd"
mkdir -p "$WORK/usd" "$OUT" "$BUILD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export WARP_CACHE_PATH=/tmp/dexonomy-export-$(id -u)/warp
ulimit -v 16000000
cd "$REPO"
echo "$(hostname): $WORKERS workers, out $OUT, shards ${*:-all}"

if [ "${SKIP_GRASPS:-0}" != 1 ]; then
    "$DEX_PY" tools/dataset/export_training_grasps.py --campaign "$CAMPAIGN" --out "$BUILD" "${SHARD_ARGS[@]}" \
        --workers 33
fi
"$DEX_PY" tools/dataset/export_training_assets.py --out "$BUILD" "${SHARD_ARGS[@]}" --objects-root "$OBJECTS" \
    --usd-dir "$WORK/usd" --workers "$WORKERS"
# checks run on CPU only: never create CUDA contexts on GPUs other jobs are using
CUDA_VISIBLE_DEVICES= "$RL_PY" -B tools/dataset/check_training_dataset.py --out "$BUILD" --usd-dir "$WORK/usd" \
    --objects-root "$OBJECTS" --hand-xml "$HAND_XML" --workers "$WORKERS" \
    --grasps-per-object "${GRASPS_PER_OBJECT:-20}"
# USD 25.05's multithreaded physics parser (RL .venv) crashes at random on objects with many colliders
CUDA_VISIBLE_DEVICES= PXR_WORK_THREAD_LIMIT=1 "$RL_PY" -B tools/dataset/check_training_newton.py --out "$BUILD" --usd-dir "$WORK/usd" \
    --objects "${NEWTON_OBJECTS:-16}" --workers "$WORKERS"

tar -C "$WORK" -cf "$OUT/.usd.tar.partial" usd
mv "$OUT/.usd.tar.partial" "$OUT/usd.tar"
"$DEX_PY" tools/dataset/pack_training_dataset.py --build "$BUILD" --out "$OUT" --workers "$WORKERS"
rm -f "$BUILD"/shard_*.npz "$BUILD/objects.npz"
echo "done: $(du -sh "$OUT" | cut -f1) in $OUT, $(ls "$WORK/usd" | wc -l) objects"
