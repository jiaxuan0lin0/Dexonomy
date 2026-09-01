#!/bin/sh
set -eu

# THROWAWAY TESTS ONLY.  Production uses authenticated OpenSSH in
# run_crane0_directport_namespace.sh; never pass this helper to production.

host=${DEXONOMY_DIRECTPORT_HOST:?DEXONOMY_DIRECTPORT_HOST is required}
port=${DEXONOMY_DIRECTPORT_PORT:?DEXONOMY_DIRECTPORT_PORT is required}

case "$host" in
    *[!A-Za-z0-9._:-]*|'')
        echo "unsafe DEXONOMY_DIRECTPORT_HOST: $host" >&2
        exit 64
        ;;
esac
case "$port" in
    *[!0-9]*|'')
        echo "invalid DEXONOMY_DIRECTPORT_PORT: $port" >&2
        exit 64
        ;;
esac
if [ "$port" -lt 1024 ] || [ "$port" -gt 65535 ]; then
    echo "DEXONOMY_DIRECTPORT_PORT is outside 1024..65535: $port" >&2
    exit 64
fi

# sshfs appends ordinary ssh arguments.  A directport endpoint already speaks
# raw SFTP, so intentionally ignore those arguments and connect exactly once.
exec /usr/bin/nc -N -w 10 "$host" "$port"
