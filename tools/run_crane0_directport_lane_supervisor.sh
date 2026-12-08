#!/bin/bash
set -euo pipefail

readonly LOGICAL_REPO=.
readonly LOGICAL_ENV=~/miniconda3/envs/dexonomy-gpu
readonly CAMPAIGN_ROOT=$LOGICAL_REPO/output/production/sharpa_dgn_full_e10_catalog_v3_onegpu
readonly BOOTSTRAP_CAMPAIGN_ROOT=$LOGICAL_REPO/output/production/sharpa_dgn_full_e10_independent_r1
readonly MAX_ATTEMPTS=1

usage() {
    cat <<'EOF'
Usage: run_crane0_directport_lane_supervisor.sh [--dry-run]

Runs exactly family 16+SLURM_LOCALID through the authenticated SSHFS namespace
launcher and the frozen logical v5 dispatcher.  A successful family exits;
a nonzero attempt cleans up SSHFS and fails closed without automatic relaunch.
EOF
}

die() {
    echo "directport lane supervisor: $*" >&2
    exit 64
}

lane_mounts() {
    local prefix=/tmp/dexonomy-directport-${SLURM_JOB_ID}-lane-${SLURM_LOCALID}.
    /usr/bin/findmnt -rn -t fuse.sshfs -o TARGET | /bin/grep -F "$prefix" || true
}

require_lane_unmounted() {
    local attempt mounts
    for attempt in $(/usr/bin/seq 1 50); do
        mounts=$(lane_mounts)
        [[ -z $mounts ]] && return 0
        /bin/sleep 0.1
    done
    mounts=$(lane_mounts)
    die "lane SSHFS mount remained after launcher exit: $mounts"
}

record_complete() {
    local family=$1
    local attempts=$2
    local status_root=$DEXONOMY_NODE_CACHE_ROOT/directport-lane-status
    /bin/mkdir -p "$status_root"
    /bin/chmod 700 "$status_root"
    "$DEXONOMY_NODE_ENV_ROOT/bin/python" -I -c '
import json
import os
import pathlib
import sys
import time

root = pathlib.Path(sys.argv[1])
family = int(sys.argv[2])
attempts = int(sys.argv[3])
path = root / f"family-{family:02d}.complete.json"
payload = (json.dumps({"schema": "dexonomy-directport-lane-complete-v1",
                       "family": family, "attempts": attempts,
                       "job_id": os.environ["SLURM_JOB_ID"],
                       "local_id": int(os.environ["SLURM_LOCALID"]),
                       "completed_unix_ns": time.time_ns()},
                      sort_keys=True, separators=(",", ":")) + "\n").encode()
try:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
except FileExistsError:
    existing = json.loads(path.read_text())
    if existing.get("family") != family:
        raise SystemExit(f"conflicting completion record: {path}")
else:
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
print(path)
' "$status_root" "$family" "$attempts"
}

dry_run=0
case ${1-} in
    '') ;;
    --dry-run) dry_run=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown argument: $1" ;;
esac

[[ ${SLURM_LOCALID-} =~ ^[0-7]$ ]] || die "SLURM_LOCALID must be 0..7"
[[ -n ${SLURM_JOB_ID-} ]] || die "SLURM_JOB_ID is required"
[[ ${CUDA_VISIBLE_DEVICES-} == 0 ]] || die "each Slurm rank must expose one logical GPU as CUDA_VISIBLE_DEVICES=0"
: "${DEXONOMY_NAMESPACE_LAUNCHER_LOCAL:?DEXONOMY_NAMESPACE_LAUNCHER_LOCAL is required}"
: "${DEXONOMY_NAMESPACE_LAUNCHER_SHA256:?DEXONOMY_NAMESPACE_LAUNCHER_SHA256 is required}"
: "${DEXONOMY_NODE_ENV_ROOT:?DEXONOMY_NODE_ENV_ROOT is required}"
: "${DEXONOMY_NODE_CACHE_ROOT:?DEXONOMY_NODE_CACHE_ROOT is required}"
: "${DEXONOMY_SFTP_SUBSYSTEM_SUFFIX:?DEXONOMY_SFTP_SUBSYSTEM_SUFFIX is required}"
[[ $DEXONOMY_SFTP_SUBSYSTEM_SUFFIX =~ ^-[0-9a-f]{32}$ ]] || die "invalid SFTP subsystem suffix"
[[ $DEXONOMY_NAMESPACE_LAUNCHER_LOCAL == /tmp/* && -x $DEXONOMY_NAMESPACE_LAUNCHER_LOCAL && ! -L $DEXONOMY_NAMESPACE_LAUNCHER_LOCAL ]] || die "namespace launcher is not a node-local regular executable"
launcher_sha=$(/usr/bin/sha256sum "$DEXONOMY_NAMESPACE_LAUNCHER_LOCAL")
launcher_sha=${launcher_sha%% *}
[[ $launcher_sha == "$DEXONOMY_NAMESPACE_LAUNCHER_SHA256" ]] || die "namespace launcher SHA256 mismatch"

readonly family=$((16 + SLURM_LOCALID))
printf -v family_two_digits '%02d' "$family"
export DEXONOMY_SFTP_SUBSYSTEM=family$family_two_digits$DEXONOMY_SFTP_SUBSYSTEM_SUFFIX

readonly -a science_command=(
    "$LOGICAL_ENV/bin/python"
    "$LOGICAL_REPO/tools/run_epoch_pipeline_family_dispatch_v5.py"
    --campaign-root "$CAMPAIGN_ROOT"
    --bootstrap-campaign-root "$BOOTSTRAP_CAMPAIGN_ROOT"
    --families "$family"
    --n-cfg 0
    --gpus 0
    --stage-mode barrier_all_gpus
    --repo "$LOGICAL_REPO"
    --dexrun "$LOGICAL_ENV/bin/dexrun"
    --init-workers 12
    --eval-workers 12
    --processes-per-grasp-gpu 12
)

if ((dry_run)); then
    printf 'family=%s subsystem=%s\n' "$family" "$DEXONOMY_SFTP_SUBSYSTEM"
    printf 'launcher=%q' "$DEXONOMY_NAMESPACE_LAUNCHER_LOCAL"
    printf ' %q' -- "${science_command[@]}"
    printf '\n'
    exit 0
fi

attempt=0
while ((attempt < MAX_ATTEMPTS)); do
    attempt=$((attempt + 1))
    require_lane_unmounted
    echo "family=$family attempt=$attempt starting authenticated namespace" >&2
    set +e
    "$DEXONOMY_NAMESPACE_LAUNCHER_LOCAL" -- "${science_command[@]}"
    return_code=$?
    set -e
    require_lane_unmounted
    if ((return_code == 0)); then
        completion_path=$(record_complete "$family" "$attempt")
        echo "family=$family complete attempts=$attempt record=$completion_path" >&2
        exit 0
    fi
    echo "family=$family attempt=$attempt exited=$return_code; automatic relaunch disabled" >&2
    exit "$return_code"
done
die "lane exhausted its bounded attempt budget"
