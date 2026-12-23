# shellcheck shell=bash
# Source this file from every shell entrypoint under rust_acquisition/ (plan §9.0):
#
#     source rust_acquisition/oracle/guards/env.sh
#
# It puts this directory on PYTHONPATH (so every Python child loads sitecustomize.py
# and installs the guards) and exports the guard-managed environment computed by the
# Python implementation: MCT_NO_HW=1, MCT_DATAJOINT=off, DJ_HOST=127.0.0.1, DJ_PORT=9,
# DJ_USER=nobody, DJ_PASS=, an empty HOME, and the list of blocked production hosts.
#
# Hardware entrypoints (WP52/WP60+) set MCT_NO_HW=0 *before* sourcing; that is
# refused when CI=true. Sourcing fails (non-zero return) if the guards cannot be
# installed, so use it under `set -e` or check the status.

_mct_guards_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || return 1
_mct_repo_root="$(cd "${_mct_guards_dir}/../../.." && pwd)" || return 1

export MCT_NO_HW="${MCT_NO_HW:-1}"
export MCT_DATAJOINT="${MCT_DATAJOINT:-off}"
case ":${PYTHONPATH:-}:" in
    *":${_mct_guards_dir}:"*) ;;
    *) export PYTHONPATH="${_mct_guards_dir}${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac

_mct_guard_exports="$(cd "${_mct_repo_root}" && "${MCT_PYTHON:-python3}" -m rust_acquisition.oracle.guards --shell-env)" || {
    echo "[mct-guards] FATAL: could not install the rust_acquisition guards" >&2
    unset _mct_guards_dir _mct_repo_root _mct_guard_exports
    return 97
}
eval "${_mct_guard_exports}"
unset _mct_guards_dir _mct_repo_root _mct_guard_exports
