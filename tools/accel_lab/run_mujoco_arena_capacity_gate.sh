#!/usr/bin/env bash
set -euo pipefail

readonly repo=.
readonly python_bin=~/miniconda3/envs/dexonomy-gpu/bin/python

cd "$repo"
exec "$python_bin" tools/accel_lab/mujoco_arena_capacity_gate.py "$@"
