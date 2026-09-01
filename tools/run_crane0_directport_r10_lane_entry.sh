#!/bin/bash
set -euo pipefail

# Frozen admission state inherited from the admitted crane0 job 62617.
export DEXONOMY_V5_AUDITOR_PATH=/tmp/dexonomy-v6-62617.KKLz1M/code/tools/verify_sharpa_storage_audit_envelope_v6.py
export DEXONOMY_V5_AUDITOR_SHA256=a7c6a16c27399f56f712b1dec4ab0cb7f23ff146eaa1809537c98889f9d2f0ad
export DEXONOMY_V5_PROFILE=crane0
export DEXONOMY_V5_SNAPSHOT_ROOT=/tmp/dexonomy-v6-62617.KKLz1M/code/output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b
export DEXONOMY_V6_ADMISSION_BOOT_ID=59fa101a-a37a-477e-a688-8920a26997f7
export DEXONOMY_V6_ADMISSION_JOB_ID=62617
export DEXONOMY_V6_ADMISSION_MONOTONIC_NS=230679680078466
export DEXONOMY_V6_ADMISSION_NODE=crane0
export DEXONOMY_V6_ADMISSION_WALL_TIME_NS=1787938671660419774
export DEXONOMY_V6_AUDITED_SNAPSHOT_ROOT=output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b
export DEXONOMY_V6_ENVELOPE_LOCAL_PATH=/tmp/dexonomy-v6-62617.KKLz1M/storage-audit-envelope.json
export DEXONOMY_V6_ENVELOPE_PATH=output/production/audit_attestations/crane0-v6-storage-audit-20260828T172252Z-final.json
export DEXONOMY_V6_ENVELOPE_SHA256=a178f37cc3cceaa07f2611cf64a93d635392d9467677c4199aea397017b29fed
export DEXONOMY_V6_ENV_ARCHIVE_PATH=~/.cache/dexonomy-env-stage/dexonomy-gpu-20260829.tar.zst
export DEXONOMY_V6_ENV_ARCHIVE_SHA256=3f7c1cb6077bd595a51fd5a8be9a408799e7dd3eb54129a6d3fe7bfd438e6290
export DEXONOMY_V6_JOB_NONCE=cf3d52df094db8a1f38b8731cb0cf390f140a5dd4bb970218e27b21e8c1137b3
export DEXONOMY_V6_LAUNCH_ARCHIVE_PATH=output/production/launch_bundles/dexonomy-v6-launch-code-20260828T173519Z-r9.tar.zst
export DEXONOMY_V6_LAUNCH_ARCHIVE_SHA256=1105555d3ba00b073d0b82faeb349f4b4fb67ead18b35e40f69a72518fa3553f
export DEXONOMY_V6_LOCAL_CODE_ROOT=/tmp/dexonomy-v6-62617.KKLz1M/code
export DEXONOMY_V6_LOCAL_ENV_ROOT=/tmp/jiaxuan-dexonomy-stage/env-conda-pack-20260829
export DEXONOMY_V6_LOCAL_SNAPSHOT_ROOT=/tmp/dexonomy-v6-62617.KKLz1M/code/output/production/source_snapshots/dexonomy-v5-sharpa-218c129e486d6e08314dcb3c869ffb86bb40f20594d312d039f943c2cf8bcc2b
export DEXONOMY_V6_RAW_RESULT_SHA256=7c3d1dfd683f577199fe33efb40a87fdfae0a803a66aaf3186810c88232e479d
export DEXONOMY_V6_STORAGE_EXPIRES_AT_UTC=2026-08-28T19:23:23Z
export DEXONOMY_V6_STORAGE_ISSUED_AT_UTC=2026-08-28T17:23:23Z
export DEXONOMY_V6_STORAGE_NONCE=a80f94714b44c1a738ea25523b67bcea833268f814bb6bc815899b4cc75a608b
export DEXONOMY_V6_ZSTD_PATH=output/production/launch_bundles/zstd-linux-x86_64-479620d20f6ec48f.bin
export DEXONOMY_V6_ZSTD_SHA256=479620d20f6ec48f251d6bd37046611016ed9a69afd6531a1f013a0f4622965a

# Authenticated family router and node-local immutable launch inputs.
export DEXONOMY_DIRECTPORT_HOST=10.10.10.100
export DEXONOMY_DIRECTPORT_PORT=40230
export DEXONOMY_DIRECTPORT_USER=jiaxuan
export DEXONOMY_DIRECTPORT_REMOTE_ROOT=/data
export DEXONOMY_REMOTE_DATA_RELATIVE=.
export DEXONOMY_SFTP_SUBSYSTEM_SUFFIX=-0941100e2f3496d2c091c0f09cf63632
export DEXONOMY_SSHFS_LOCAL=/tmp/dexonomy-directport-clientdry-801fee45c1ccd650/sshfs
export DEXONOMY_SSH_IDENTITY_LOCAL=/tmp/dexonomy-directport-auth-62617/id_ed25519
export DEXONOMY_SSH_KNOWN_HOSTS_LOCAL=/tmp/dexonomy-directport-auth-62617/known_hosts-r10
export DEXONOMY_SSH_IDENTITY_SHA256=fb610c60a4b309e174d8998af61ae4bcfab39085a4d38068d863807aa9172896
export DEXONOMY_SSH_KNOWN_HOSTS_SHA256=3b260a64aa38e53792a58b56e2599533d54d81f794d66d8bd629de133ac368e4
export DEXONOMY_NODE_SOURCE_ROOT=/tmp/dexonomy-c0-local-stage-62617-v1.
export DEXONOMY_NODE_TOOLS_ROOT=/tmp/dexonomy-v6-62617.KKLz1M/code/tools
export DEXONOMY_NODE_ENV_ROOT=/tmp/jiaxuan-dexonomy-stage/env-conda-pack-20260829
export DEXONOMY_NODE_CACHE_ROOT=/tmp/jiaxuan-dexonomy-stage/cache
export ORIGINAL_DEXRUN_LOCAL=/tmp/dexonomy-directport-clientdry-801fee45c1ccd650/original-dexrun
export DEXONOMY_NAMESPACE_LAUNCHER_LOCAL=/tmp/dexonomy-directport-clientdry-801fee45c1ccd650/run_namespace-r10-cleanup.sh
export DEXONOMY_NAMESPACE_LAUNCHER_SHA256=5dc3b5d6c6f93ad3b74d49fa0f1482808bca4af59b5354bed0e4272d01a7eb16

readonly LANE_SUPERVISOR=/tmp/dexonomy-directport-clientdry-801fee45c1ccd650/lane-supervisor-r10-production.sh
readonly EXPECTED_LANE_SUPERVISOR_SHA256=0c61dd71d6ecdc3d14482ef832c80d7724a3e786e7c83661b87236eeb54c5975
[[ -f $LANE_SUPERVISOR && ! -L $LANE_SUPERVISOR && -x $LANE_SUPERVISOR ]] || {
    echo "lane entry: invalid node-local lane supervisor" >&2
    exit 64
}
lane_supervisor_sha=$(/usr/bin/sha256sum "$LANE_SUPERVISOR")
lane_supervisor_sha=${lane_supervisor_sha%% *}
[[ $lane_supervisor_sha == "$EXPECTED_LANE_SUPERVISOR_SHA256" ]] || {
    echo "lane entry: lane supervisor SHA256 mismatch" >&2
    exit 64
}

exec "$LANE_SUPERVISOR" "$@"
