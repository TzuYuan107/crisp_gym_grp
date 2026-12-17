#!/usr/bin/env bash
# CycloneDDS receive buffer for large ROS 2 messages, e.g. 1080p GoPro images (~6 MB each).
#
# Why: Linux caps UDP receive buffers at net.core.rmem_max (default 212992 B = 208 KB). Cyclone
# splits a 6 MB image into many UDP packets; when the buffer overflows, one packet is lost and
# the whole frame is dropped (2026-12-17: 1 of ~360 GoPro frames arrived in 6 s).
# Fix (ROS 2 docs, "DDS tuning", Cyclone DDS): raise the kernel limit once per machine, and ask
# Cyclone for a 10 MB socket receive buffer in every terminal.
#
# Usage
#   source dds_buffers.sh              every terminal; done by the pixi activation scripts
#                                      (scripts/set_env.sh) and FastUMI_Data/ros2_env.sh
#   sudo bash dds_buffers.sh install   once per machine: raise the kernel limit (survives reboot)
#   bash dds_buffers.sh                show the status (exit 1 if the kernel limit is too small)
#
# When sourced:
#   kernel limit >= 10 MB  append the 10 MB setting to CYCLONEDDS_URI. An existing config (e.g. a
#                          robot network interface file) is kept; nothing is added twice.
#   kernel limit <  10 MB  leave CYCLONEDDS_URI alone and print a warning. Asking Cyclone for
#                          min=10MB here would stop every ROS node from starting.
# DDS_RMEM_MAX=<bytes> replaces the kernel value (tests only).
# Design log: docs/dds-large-images.md. The same script lives in master_thesis_difussion_il.

_dds_min_bytes=10485760  # 10 MB: the minimum Cyclone is asked for
_dds_sysctl_file=/etc/sysctl.d/10-cyclone-max.conf
_dds_sysctl_value=2147483647  # value from the ROS 2 docs; only a ceiling, each socket asks for its own size
_dds_fragment='<CycloneDDS><Domain><Internal><SocketReceiveBufferSize min="10MB"/></Internal></Domain></CycloneDDS>'
_dds_self="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

_dds_rmem_max() {
    local value="${DDS_RMEM_MAX:-$(cat /proc/sys/net/core/rmem_max 2>/dev/null)}"
    case "$value" in
        '' | *[!0-9]*) echo 0 ;;
        *) echo "$value" ;;
    esac
}

_dds_apply() {
    local rmem
    rmem="$(_dds_rmem_max)"
    if [ "$rmem" -lt "$_dds_min_bytes" ]; then
        echo "[dds_buffers] WARNING: net.core.rmem_max is ${rmem} B (< 10 MB): large ROS 2 messages" \
            "such as 1080p GoPro images will be dropped." >&2
        echo "[dds_buffers]          Fix once per machine: sudo bash ${_dds_self} install" >&2
        return 0
    fi
    case "${CYCLONEDDS_URI:-}" in
        *SocketReceiveBufferSize*) ;;  # already set: sourced twice, or the user's own config
        '') export CYCLONEDDS_URI="$_dds_fragment" ;;
        *) export CYCLONEDDS_URI="${CYCLONEDDS_URI},${_dds_fragment}" ;;
    esac
}

_dds_install() {
    if [ "$(id -u)" -ne 0 ]; then
        echo "[dds_buffers] needs root: sudo bash ${_dds_self} install" >&2
        return 1
    fi
    printf '# CycloneDDS large ROS 2 messages (e.g. GoPro images). Written by %s\nnet.core.rmem_max=%s\n' \
        "$_dds_self" "$_dds_sysctl_value" >"$_dds_sysctl_file" || return 1
    sysctl -p "$_dds_sysctl_file" || return 1
    echo "[dds_buffers] done: ${_dds_sysctl_file}. Open a new terminal (or re-enter the pixi shell)."
}

_dds_status() {
    local rmem
    rmem="$(_dds_rmem_max)"
    echo "kernel net.core.rmem_max : ${rmem} B (need >= ${_dds_min_bytes})"
    if [ -f "$_dds_sysctl_file" ]; then
        echo "persistent setting       : ${_dds_sysctl_file}"
    else
        echo "persistent setting       : missing (${_dds_sysctl_file})"
    fi
    echo "CYCLONEDDS_URI           : ${CYCLONEDDS_URI:-<unset>}"
    if [ "$rmem" -lt "$_dds_min_bytes" ]; then
        echo "status                   : TOO SMALL -> sudo bash ${_dds_self} install"
        return 1
    fi
    echo "status                   : ok"
}

if [ "${BASH_SOURCE[0]}" != "$0" ]; then
    _dds_apply
else
    case "${1:-}" in
        install) _dds_install ;;
        '' | status) _dds_status ;;
        *) echo "usage: source $0 | sudo bash $0 install | bash $0 [status]" >&2; false ;;
    esac
    _dds_rc=$?
fi

unset -f _dds_rmem_max _dds_apply _dds_install _dds_status
unset _dds_min_bytes _dds_sysctl_file _dds_sysctl_value _dds_fragment _dds_self
if [ "${BASH_SOURCE[0]}" = "$0" ]; then exit "$_dds_rc"; fi
