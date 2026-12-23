#!/usr/bin/env bash
# Run every WP01 gate that can run in this environment, then render RESULTS.md.
#
#   ./run_all.sh            all gates (about 20 minutes, uses the whole CPU)
#   ./run_all.sh --quick    G0, G1, demosaic bench and the self-tests only
#
# Exit status: 0 if no gate failed (gates blocked on EXT-4 exit 75 and are
# reported as pending, not as failures); 1 if any gate failed.
#
# Hardware-free: no cameras, no Spinnaker, no network traffic, no DataJoint.
set -u
cd "$(dirname "$0")"

quick=0
[ "${1:-}" = "--quick" ] && quick=1

failed=0
declare -a summary=()

run_gate() {
    local name="$1"; shift
    echo "=== ${name}: $*"
    "$@"
    local rc=$?
    case "${rc}" in
        0)  summary+=("${name}: ok") ;;
        75) summary+=("${name}: pending EXT-4") ;;
        *)  summary+=("${name}: FAILED (exit ${rc})"); failed=1 ;;
    esac
}

run_gate "self-tests" python3 -m pytest tests -q -p no:cacheprovider
run_gate "G0" python3 g0_nvenc_probe.py
run_gate "G1" python3 g1_nvenc_sessions.py
run_gate "demosaic" python3 bench_demosaic.py
if [ "${quick}" -eq 0 ]; then
    run_gate "G1x" python3 g1x_x265_lane.py
    run_gate "G3" python3 g3_mkv_remux.py
    run_gate "G4 local dry run" python3 g4_processing_decode.py /data/rust-acq-test/g4_kit \
        --report results/g4_local_dryrun.json --label "development container dry run (not the processing image)"
fi
python3 render_results.py

echo
echo "=== summary"
printf '%s\n' "${summary[@]}"
exit "${failed}"
