#!/usr/bin/env bash
# Self-test of the global guards (plan §9.0, WP09). Hardware-free and DataJoint-free.
#
#   rust_acquisition/ci/guards_selftest.sh            # full self-test
#   rust_acquisition/ci/guards_selftest.sh -k canary  # extra args go to pytest
#
# Run by CI before any other Python job and by the integrator (WP99) after every
# merge. It proves that
#   1. `synchronize_to_datajoint` raises the guard error with zero :3306 socket
#      attempts in the guard's socket log;
#   2. importing the real PySpin under MCT_NO_HW=1 fails with the guard error,
#      while a fake installed as sys.modules["PySpin"] imports;
#   3. the pytest plugin `rust_acquisition.oracle.guards` is loaded (canary), and
#      the canary fails when it is not.
#
# The script never imports the real PySpin successfully, never opens a Spinnaker
# system and never opens a socket to a DataJoint server.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
GUARDS_DIR="${REPO_ROOT}/rust_acquisition/oracle/guards"
PYTHON="${MCT_PYTHON:-python3}"
PLUGIN="rust_acquisition.oracle.guards"

step() { printf '\n=== %s\n' "$*"; }
fail() { printf 'guards_selftest: FAIL: %s\n' "$*" >&2; exit 1; }

cd "${REPO_ROOT}"

# The self-test always runs with both guards on, whatever the caller exported.
export MCT_NO_HW=1
export MCT_DATAJOINT=off
export PYTHONDONTWRITEBYTECODE=1

step "1/5 shell entrypoint: source env.sh, then check the guard state"
# shellcheck source=../oracle/guards/env.sh
source "${GUARDS_DIR}/env.sh"
[ "${DJ_HOST}" = "127.0.0.1" ] || fail "DJ_HOST is '${DJ_HOST}', not loopback"
[ "${DJ_PORT}" = "9" ] || fail "DJ_PORT is '${DJ_PORT}'"
[ ! -e "${HOME}/.datajoint_config.json" ] || fail "HOME still holds a .datajoint_config.json"
"${PYTHON}" -m "${PLUGIN}" --check

step "2/5 trip: real PySpin import under MCT_NO_HW=1 must fail with the guard error"
if "${PYTHON}" -c "import importlib.machinery as m, sys; sys.exit(0 if m.PathFinder.find_spec('PySpin') else 1)"; then
    set +e
    out="$(MCT_NO_HW=1 "${PYTHON}" -c "import PySpin" 2>&1)"
    rc=$?
    set -e
    printf '%s\n' "${out}" | tail -n 1
    [ "${rc}" -ne 0 ] || fail "import PySpin succeeded under MCT_NO_HW=1"
    printf '%s' "${out}" | grep -qF "real PySpin blocked (MCT_NO_HW=1)" || fail "import PySpin failed, but not with the guard error"
else
    echo "the vendor PySpin is not installed on this machine: direct trip not applicable (the pytest suite still runs the synthetic-vendor trip test)"
fi

step "3/5 trip: synchronize_to_datajoint + zero :3306 attempts; fake PySpin; policy tests"
# -p loads the plugin; the repository root is on PYTHONPATH so the dotted name resolves.
# -rs prints the reason of every skip, so nothing is skipped silently.
PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}" "${PYTHON}" -m pytest -p "${PLUGIN}" -p no:cacheprovider -rs \
    "${GUARDS_DIR}/selftest" "$@"

step "4/5 canary alone, the way other CI jobs include it"
PYTHONPATH="${REPO_ROOT}:${PYTHONPATH}" "${PYTHON}" -m pytest -p "${PLUGIN}" -p no:cacheprovider -q \
    "${GUARDS_DIR}/selftest/test_guards_canary.py"

step "5/5 guard state after the run"
"${PYTHON}" -m "${PLUGIN}" --check

printf '\nguards_selftest: PASS\n'
