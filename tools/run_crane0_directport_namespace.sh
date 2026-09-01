#!/bin/bash
set -euo pipefail

readonly EXPECTED_UID=1693400025
readonly EXPECTED_SSHFS_SHA256=6e9fa1d72e59a5ebc426aca9c0f91bbb6fadd8d1858545941cd26f999a4edd26
readonly EXPECTED_ORIGINAL_DEXRUN_SHA256=564f3f89d696a6142c3b22d78634419e886ab6bd2d57af668e46dc87f74ca759
readonly EXPECTED_LOCAL_PYTHON_SHA256=f15221d80703f980b4df5b935dea9eb7c4f84a223751f30c9bee58bf54eb5361
readonly EXPECTED_SHARPA_XML_SHA256=ecb627be69ce733d7d1646f58ba8176b65b8176b31578dab68d354566a8c6deb
readonly EXPECTED_SHARPA_SKELETON_SHA256=5b9f60331d015489849cadba27c90e1f184c3a5817cc82578d2649a1b6b38002
readonly EXPECTED_LANE_COUNT=8
readonly EXPECTED_CPUS_PER_LANE=13
readonly EXPECTED_ALLOCATED_CPUS=104
readonly LOGICAL_REPO=.
readonly LOGICAL_ENV=~/miniconda3/envs/dexonomy-gpu
readonly -a REQUIRED_AUDIT_ENV=(
    DEXONOMY_V5_AUDITOR_PATH
    DEXONOMY_V5_AUDITOR_SHA256
    DEXONOMY_V5_PROFILE
    DEXONOMY_V5_SNAPSHOT_ROOT
    DEXONOMY_V6_ADMISSION_BOOT_ID
    DEXONOMY_V6_ADMISSION_JOB_ID
    DEXONOMY_V6_ADMISSION_MONOTONIC_NS
    DEXONOMY_V6_ADMISSION_NODE
    DEXONOMY_V6_ADMISSION_WALL_TIME_NS
    DEXONOMY_V6_AUDITED_SNAPSHOT_ROOT
    DEXONOMY_V6_ENVELOPE_LOCAL_PATH
    DEXONOMY_V6_ENVELOPE_PATH
    DEXONOMY_V6_ENVELOPE_SHA256
    DEXONOMY_V6_ENV_ARCHIVE_PATH
    DEXONOMY_V6_ENV_ARCHIVE_SHA256
    DEXONOMY_V6_JOB_NONCE
    DEXONOMY_V6_LAUNCH_ARCHIVE_PATH
    DEXONOMY_V6_LAUNCH_ARCHIVE_SHA256
    DEXONOMY_V6_LOCAL_CODE_ROOT
    DEXONOMY_V6_LOCAL_ENV_ROOT
    DEXONOMY_V6_LOCAL_SNAPSHOT_ROOT
    DEXONOMY_V6_RAW_RESULT_SHA256
    DEXONOMY_V6_STORAGE_EXPIRES_AT_UTC
    DEXONOMY_V6_STORAGE_ISSUED_AT_UTC
    DEXONOMY_V6_STORAGE_NONCE
    DEXONOMY_V6_ZSTD_PATH
    DEXONOMY_V6_ZSTD_SHA256
)

die() {
    echo "directport namespace: $*" >&2
    exit 64
}

require_absolute_regular() {
    local label=$1
    local path=$2
    [[ $path == /* ]] || die "$label is not absolute: $path"
    [[ ! -L $path && -f $path ]] || die "$label is absent, not regular, or a symlink: $path"
}

require_absolute_directory() {
    local label=$1
    local path=$2
    [[ $path == /* ]] || die "$label is not absolute: $path"
    [[ ! -L $path && -d $path ]] || die "$label is absent, not a directory, or a symlink: $path"
}

verify_sha256() {
    local label=$1
    local path=$2
    local expected=$3
    local actual
    actual=$(/usr/bin/sha256sum "$path")
    actual=${actual%% *}
    [[ $actual == "$expected" ]] || die "$label SHA256 mismatch: $actual != $expected"
}

preserve_audit_environment() {
    local name
    for name in "${REQUIRED_AUDIT_ENV[@]}"; do
        [[ -v $name && -n ${!name} ]] || die "required frozen audit environment is absent: $name"
        export "$name"
    done
    [[ ${#DEXONOMY_V6_JOB_NONCE} == 64 ]] || die "DEXONOMY_V6_JOB_NONCE is not 64 characters"
}

apply_lane_affinity_and_reexec() {
    local self=$1
    shift
    if [[ ${DEXONOMY_LANE_AFFINITY_APPLIED:-0} == 1 ]]; then
        [[ -n ${DEXONOMY_LANE_CPU_LIST-} ]] || die "lane affinity marker lacks its CPU list"
        return 0
    fi
    [[ ${SLURM_LOCALID-} =~ ^[0-7]$ ]] || die "SLURM_LOCALID must be 0..7"
    export DEXONOMY_LANE_AFFINITY_APPLIED=1
    exec /usr/bin/python3 -I -c '
import json
import os
import sys

expected_cpus = int(sys.argv[1])
cpus_per_lane = int(sys.argv[2])
lane_count = int(sys.argv[3])
local_id = int(os.environ["SLURM_LOCALID"])
allowed = sorted(os.sched_getaffinity(0))
if len(allowed) != expected_cpus:
    raise SystemExit(f"expected {expected_cpus} allocated CPUs before lane split, got {len(allowed)}: {allowed}")
if not 0 <= local_id < lane_count:
    raise SystemExit(f"invalid local lane {local_id} for {lane_count} lanes")
start = local_id * cpus_per_lane
lane = allowed[start:start + cpus_per_lane]
if len(lane) != cpus_per_lane:
    raise SystemExit(f"invalid {cpus_per_lane}-CPU lane {local_id}: {lane}")
os.sched_setaffinity(0, lane)
applied = sorted(os.sched_getaffinity(0))
if applied != lane:
    raise SystemExit(f"sched_setaffinity verification failed: {applied} != {lane}")
print(json.dumps({"event": "lane_affinity", "local_id": local_id,
                  "cpus": lane, "count": len(lane)}), file=sys.stderr, flush=True)
os.environ["DEXONOMY_LANE_CPU_LIST"] = ",".join(map(str, lane))
os.execvpe(sys.argv[4], sys.argv[4:], os.environ)
' "$EXPECTED_ALLOCATED_CPUS" "$EXPECTED_CPUS_PER_LANE" "$EXPECTED_LANE_COUNT" "$self" "$@"
}

require_node_private_file() {
    local label=$1
    local path=$2
    local owner mode
    require_absolute_regular "$label" "$path"
    [[ $path == /tmp/* ]] || die "$label must be node-local under /tmp: $path"
    owner=$(/usr/bin/stat -c %u "$path")
    mode=$(/usr/bin/stat -c %a "$path")
    [[ $owner == "$EXPECTED_UID" ]] || die "$label has wrong owner: $owner"
    [[ $mode == 600 ]] || die "$label must have mode 0600: $mode"
}

bind_read_only() {
    local source=$1
    local target=$2
    [[ ! -L $source ]] || die "overlay source is a symlink: $source"
    [[ ! -L $target ]] || die "overlay target is a symlink: $target"
    /bin/mount --bind "$source" "$target"
    /bin/mount -o remount,bind,ro "$target"
}

inside_namespace() {
    local remote_data=$1
    shift
    [[ ${1-} == -- ]] || die "internal command separator is missing"
    shift
    (($# > 0)) || die "no command supplied"

    [[ $(/usr/bin/id -u) == 0 ]] || die "unshare did not map the caller to namespace uid 0"
    require_absolute_directory "remote data root" "$remote_data"
    require_absolute_directory "node-local source root" "$DEXONOMY_NODE_SOURCE_ROOT"
    require_absolute_directory "node-local tools root" "$DEXONOMY_NODE_TOOLS_ROOT"
    require_absolute_directory "node-local env root" "$DEXONOMY_NODE_ENV_ROOT"
    require_absolute_directory "node-local cache root" "$DEXONOMY_NODE_CACHE_ROOT"
    require_absolute_regular "original dexrun" "$ORIGINAL_DEXRUN_LOCAL"

    /bin/mount --make-rprivate /
    /bin/mount --bind "$remote_data" /data

    # These targets must already exist in the remote family view.  Creating
    # them here would mutate the campaign before attestation.
    require_absolute_directory "logical repo" "$LOGICAL_REPO"
    require_absolute_directory "logical dexonomy target" "$LOGICAL_REPO/dexonomy"
    require_absolute_directory "logical tools target" "$LOGICAL_REPO/tools"
    require_absolute_directory "logical Sharpa asset target" "$LOGICAL_REPO/assets/hand/sharpa"
    require_absolute_directory "logical third_party target" "$LOGICAL_REPO/third_party"
    require_absolute_directory "remote DGN target" "$LOGICAL_REPO/assets/object/DGN_5k"
    require_absolute_directory "logical env target" "$LOGICAL_ENV"

    bind_read_only "$DEXONOMY_NODE_SOURCE_ROOT/dexonomy" "$LOGICAL_REPO/dexonomy"
    bind_read_only "$DEXONOMY_NODE_TOOLS_ROOT" "$LOGICAL_REPO/tools"
    bind_read_only "$DEXONOMY_NODE_SOURCE_ROOT/assets/hand/sharpa" "$LOGICAL_REPO/assets/hand/sharpa"
    bind_read_only "$DEXONOMY_NODE_SOURCE_ROOT/third_party" "$LOGICAL_REPO/third_party"
    # Deliberately do not overlay assets or assets/object: crane0 has only a
    # partial node-local DGN_5k, while the directport family view is complete.
    bind_read_only "$DEXONOMY_NODE_ENV_ROOT" "$LOGICAL_ENV"
    bind_read_only "$ORIGINAL_DEXRUN_LOCAL" "$LOGICAL_ENV/bin/dexrun"

    verify_sha256 "logical original dexrun" "$LOGICAL_ENV/bin/dexrun" "$EXPECTED_ORIGINAL_DEXRUN_SHA256"
    verify_sha256 "logical local python" "$LOGICAL_ENV/bin/python3.10" "$EXPECTED_LOCAL_PYTHON_SHA256"
    verify_sha256 "logical Sharpa XML" "$LOGICAL_REPO/assets/hand/sharpa/right.xml" "$EXPECTED_SHARPA_XML_SHA256"
    verify_sha256 "logical Sharpa skeleton" "$LOGICAL_REPO/assets/hand/sharpa/skeleton.yaml" "$EXPECTED_SHARPA_SKELETON_SHA256"

    local dgn_fstype lane_home
    dgn_fstype=$(/usr/bin/findmnt -T "$LOGICAL_REPO/assets/object/DGN_5k" -n -o FSTYPE | /usr/bin/tail -n 1)
    [[ $dgn_fstype == fuse.sshfs ]] || die "DGN is not backed by remote SSHFS: $dgn_fstype"
    echo "DIRECTPORT_NAMESPACE_READY repo=$LOGICAL_REPO env=$LOGICAL_ENV remote_dgn=$LOGICAL_REPO/assets/object/DGN_5k" >&2
    /usr/bin/findmnt -T "$LOGICAL_REPO/assets/object/DGN_5k" -n -o TARGET,SOURCE,FSTYPE,OPTIONS >&2

    unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_DEFAULT_ENV
    lane_home=$DEXONOMY_NODE_CACHE_ROOT/home/lane-$SLURM_LOCALID
    [[ ! -L $lane_home ]] || die "node-local lane HOME is a symlink: $lane_home"
    /bin/mkdir -p "$lane_home"
    /bin/chmod 700 "$lane_home"
    export HOME=$lane_home
    export CONDA_PREFIX=$LOGICAL_ENV
    export PATH=$LOGICAL_ENV/bin:/usr/bin:/bin
    export PYTHONNOUSERSITE=1
    export PYTHONDONTWRITEBYTECODE=1
    export XDG_CACHE_HOME=$DEXONOMY_NODE_CACHE_ROOT/xdg
    export WARP_CACHE_PATH=$DEXONOMY_NODE_CACHE_ROOT/warp
    export TRITON_CACHE_DIR=$DEXONOMY_NODE_CACHE_ROOT/triton
    export MPLCONFIGDIR=$DEXONOMY_NODE_CACHE_ROOT/matplotlib
    export CUDA_CACHE_PATH=$DEXONOMY_NODE_CACHE_ROOT/cuda
    export TMPDIR=/tmp
    cd "$LOGICAL_REPO"
    exec "$@"
}

outer_mount() {
    [[ $(/usr/bin/id -u) == "$EXPECTED_UID" ]] || die "unexpected caller uid"
    [[ ${1-} == -- ]] || die "usage: $0 -- COMMAND [ARG ...]"
    shift
    (($# > 0)) || die "no command supplied"

    : "${DEXONOMY_DIRECTPORT_HOST:?DEXONOMY_DIRECTPORT_HOST is required}"
    : "${DEXONOMY_DIRECTPORT_PORT:?DEXONOMY_DIRECTPORT_PORT is required}"
    : "${DEXONOMY_DIRECTPORT_USER:?DEXONOMY_DIRECTPORT_USER is required}"
    : "${DEXONOMY_SFTP_SUBSYSTEM:?DEXONOMY_SFTP_SUBSYSTEM is required}"
    : "${DEXONOMY_DIRECTPORT_REMOTE_ROOT:?DEXONOMY_DIRECTPORT_REMOTE_ROOT is required}"
    : "${DEXONOMY_REMOTE_DATA_RELATIVE:?DEXONOMY_REMOTE_DATA_RELATIVE is required}"
    : "${DEXONOMY_SSHFS_LOCAL:?DEXONOMY_SSHFS_LOCAL is required}"
    : "${DEXONOMY_SSH_IDENTITY_LOCAL:?DEXONOMY_SSH_IDENTITY_LOCAL is required}"
    : "${DEXONOMY_SSH_KNOWN_HOSTS_LOCAL:?DEXONOMY_SSH_KNOWN_HOSTS_LOCAL is required}"
    : "${DEXONOMY_SSH_IDENTITY_SHA256:?DEXONOMY_SSH_IDENTITY_SHA256 is required}"
    : "${DEXONOMY_SSH_KNOWN_HOSTS_SHA256:?DEXONOMY_SSH_KNOWN_HOSTS_SHA256 is required}"
    : "${DEXONOMY_NODE_SOURCE_ROOT:?DEXONOMY_NODE_SOURCE_ROOT is required}"
    : "${DEXONOMY_NODE_TOOLS_ROOT:?DEXONOMY_NODE_TOOLS_ROOT is required}"
    : "${DEXONOMY_NODE_ENV_ROOT:?DEXONOMY_NODE_ENV_ROOT is required}"
    : "${DEXONOMY_NODE_CACHE_ROOT:?DEXONOMY_NODE_CACHE_ROOT is required}"
    : "${ORIGINAL_DEXRUN_LOCAL:?ORIGINAL_DEXRUN_LOCAL is required}"
    preserve_audit_environment

    [[ $DEXONOMY_DIRECTPORT_HOST =~ ^[A-Za-z0-9._:-]+$ ]] || die "unsafe SSH host"
    [[ $DEXONOMY_DIRECTPORT_PORT =~ ^[0-9]+$ ]] || die "invalid SSH port"
    ((DEXONOMY_DIRECTPORT_PORT >= 1024 && DEXONOMY_DIRECTPORT_PORT <= 65535)) || die "SSH port is outside 1024..65535"
    [[ $DEXONOMY_DIRECTPORT_USER =~ ^[A-Za-z0-9._-]+$ ]] || die "unsafe SSH user"
    [[ $DEXONOMY_SFTP_SUBSYSTEM =~ ^family(0[0-9]|[12][0-9]|3[0-2])-[0-9a-f]{32}$ ]] || die "unsafe family SFTP subsystem"
    [[ $DEXONOMY_DIRECTPORT_REMOTE_ROOT == /* && $DEXONOMY_DIRECTPORT_REMOTE_ROOT != *','* ]] || die "unsafe remote root"
    [[ $DEXONOMY_REMOTE_DATA_RELATIVE == . || $DEXONOMY_REMOTE_DATA_RELATIVE == data ]] || die "remote data relative path must be . or data"

    local self
    self=$(/usr/bin/readlink -f "$0")
    [[ $self == /tmp/* ]] || die "launcher must be node-local under /tmp: $self"
    apply_lane_affinity_and_reexec "$self" -- "$@"
    local affinity_list
    affinity_list=$(/usr/bin/python3 -I -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0)))))')
    [[ $affinity_list == "$DEXONOMY_LANE_CPU_LIST" ]] || die "lane affinity was not preserved: $affinity_list"

    require_absolute_regular "sshfs" "$DEXONOMY_SSHFS_LOCAL"
    require_node_private_file "SSH identity" "$DEXONOMY_SSH_IDENTITY_LOCAL"
    require_node_private_file "SSH known_hosts" "$DEXONOMY_SSH_KNOWN_HOSTS_LOCAL"
    verify_sha256 "SSH identity" "$DEXONOMY_SSH_IDENTITY_LOCAL" "$DEXONOMY_SSH_IDENTITY_SHA256"
    verify_sha256 "SSH known_hosts" "$DEXONOMY_SSH_KNOWN_HOSTS_LOCAL" "$DEXONOMY_SSH_KNOWN_HOSTS_SHA256"
    require_absolute_directory "node-local source root" "$DEXONOMY_NODE_SOURCE_ROOT"
    require_absolute_directory "node-local tools root" "$DEXONOMY_NODE_TOOLS_ROOT"
    require_absolute_directory "node-local env root" "$DEXONOMY_NODE_ENV_ROOT"
    require_absolute_directory "node-local cache root" "$DEXONOMY_NODE_CACHE_ROOT"
    require_absolute_regular "original dexrun" "$ORIGINAL_DEXRUN_LOCAL"
    verify_sha256 "sshfs" "$DEXONOMY_SSHFS_LOCAL" "$EXPECTED_SSHFS_SHA256"
    verify_sha256 "original dexrun" "$ORIGINAL_DEXRUN_LOCAL" "$EXPECTED_ORIGINAL_DEXRUN_SHA256"
    verify_sha256 "node-local python" "$DEXONOMY_NODE_ENV_ROOT/bin/python3.10" "$EXPECTED_LOCAL_PYTHON_SHA256"
    verify_sha256 "node-local Sharpa XML" "$DEXONOMY_NODE_SOURCE_ROOT/assets/hand/sharpa/right.xml" "$EXPECTED_SHARPA_XML_SHA256"
    verify_sha256 "node-local Sharpa skeleton" "$DEXONOMY_NODE_SOURCE_ROOT/assets/hand/sharpa/skeleton.yaml" "$EXPECTED_SHARPA_SKELETON_SHA256"

    local runtime_root mount_root sshfs_log sshfs_pid= cleanup_rc
    runtime_root=$(/usr/bin/mktemp -d "/tmp/dexonomy-directport-${SLURM_JOB_ID:-noj}-lane-${SLURM_LOCALID}.XXXXXX")
    /bin/chmod 700 "$runtime_root"
    mount_root=$runtime_root/remote
    /bin/mkdir "$mount_root"
    sshfs_log=$runtime_root/sshfs.stderr

    cleanup() {
        if (($#)); then
            cleanup_rc=$1
        else
            cleanup_rc=$?
        fi
        trap - EXIT HUP INT TERM
        set +e
        if /usr/bin/mountpoint -q "$mount_root"; then
            /usr/bin/fusermount3 -u "$mount_root"
        fi
        if [[ -n ${sshfs_pid-} ]] && /bin/kill -0 "$sshfs_pid" 2>/dev/null; then
            /bin/kill "$sshfs_pid" 2>/dev/null
        fi
        if [[ -n ${sshfs_pid-} ]]; then
            wait "$sshfs_pid" 2>/dev/null
        fi
        if /usr/bin/mountpoint -q "$mount_root"; then
            /usr/bin/fusermount3 -u "$mount_root"
        fi
        if /usr/bin/mountpoint -q "$mount_root"; then
            echo "directport namespace: cleanup left a live mount: $mount_root" >&2
            cleanup_rc=70
        else
            /bin/rmdir "$mount_root" 2>/dev/null
            /bin/rm -f "$sshfs_log" 2>/dev/null
            /bin/rmdir "$runtime_root" 2>/dev/null
        fi
        exit "$cleanup_rc"
    }
    trap 'cleanup $?' EXIT
    trap 'cleanup 129' HUP
    trap 'cleanup 130' INT
    trap 'cleanup 143' TERM

    "$DEXONOMY_SSHFS_LOCAL" -f \
        -p "$DEXONOMY_DIRECTPORT_PORT" \
        -o "IdentityFile=$DEXONOMY_SSH_IDENTITY_LOCAL" \
        -o IdentitiesOnly=yes \
        -o StrictHostKeyChecking=yes \
        -o "UserKnownHostsFile=$DEXONOMY_SSH_KNOWN_HOSTS_LOCAL" \
        -o ProxyCommand=none \
        -o BatchMode=yes \
        -o PasswordAuthentication=no \
        -o KbdInteractiveAuthentication=no \
        -o ConnectTimeout=10 \
        -o ServerAliveInterval=5 \
        -o ServerAliveCountMax=2 \
        -o "sftp_server=$DEXONOMY_SFTP_SUBSYSTEM" \
        -o idmap=user -o cache=no -o attr_timeout=0 -o entry_timeout=0 \
        -o negative_timeout=0 -o reconnect \
        "$DEXONOMY_DIRECTPORT_USER@$DEXONOMY_DIRECTPORT_HOST:$DEXONOMY_DIRECTPORT_REMOTE_ROOT" "$mount_root" \
        2>"$sshfs_log" &
    sshfs_pid=$!
    local attempt
    for attempt in $(/usr/bin/seq 1 100); do
        if /usr/bin/mountpoint -q "$mount_root"; then
            break
        fi
        if ! /bin/kill -0 "$sshfs_pid" 2>/dev/null; then
            /bin/cat "$sshfs_log" >&2
            die "sshfs exited before mounting"
        fi
        /bin/sleep 0.1
    done
    /usr/bin/mountpoint -q "$mount_root" || die "sshfs mount timed out"
    local remote_data=$mount_root
    if [[ $DEXONOMY_REMOTE_DATA_RELATIVE == data ]]; then
        remote_data=$mount_root/data
    fi
    require_absolute_directory "remote data directory" "$remote_data"

    set +e
    /usr/bin/unshare -Urm -- "$self" __inside "$remote_data" -- "$@"
    local child_return_code=$?
    set -e
    cleanup "$child_return_code"
}

if [[ ${1-} == __inside ]]; then
    shift
    inside_namespace "$@"
else
    outer_mount "$@"
fi
