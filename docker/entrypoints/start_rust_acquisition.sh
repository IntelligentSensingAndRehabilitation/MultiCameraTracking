#!/usr/bin/env bash
# Start the Rust acquisition server (mct-acq) and its DataJoint bridge.
#
# Replaces start_acquisition_gui.sh for the Rust backend (compose override:
# docker/docker-compose.rust.yml). Order and rules (plan section 5.3):
#
#   1. cd /            Both processes MUST share the working directory "/":
#                      recording file names (data/{subject}/{date}/...) and
#                      data/recordings.db are relative paths.
#   2. mct-acq         The acquisition server opens, and if needed creates,
#                      data/recordings.db. With MCT_DJ_STARTUP_SYNC=1 it waits
#                      for the bridge and then synchronises with DataJoint in
#                      the background.
#   3. DJ bridge       Started only once the database exists; it refuses to
#                      start (exit 2) from another directory or without the
#                      database, so it can never create an empty one.
#   4. frontend        Served as before (unchanged React bundle).
#
# If either backend process exits, the other is stopped and the container
# exits with that status, so the restart policy sees the failure. SIGTERM is
# forwarded to mct-acq first: it finalizes open video files (the compose
# override sets a long enough stop_grace_period).
#
# Settings (all optional):
#   MCT_ACQ_BIN              server binary            (default /usr/local/bin/mct-acq)
#   MCT_DJ_BRIDGE_PORT       bridge port, loopback    (default 8010; never 8000)
#   MCT_DB_WAIT_S            wait for the database    (default 60 seconds)
#   MCT_SERVE_FRONTEND       0 = backend only         (default 1)
#   MCT_ENTRYPOINT_DRY_RUN   1 = print the plan, start nothing

set -euo pipefail

MCT_ACQ_BIN="${MCT_ACQ_BIN:-/usr/local/bin/mct-acq}"
BRIDGE_HOST="127.0.0.1"
BRIDGE_PORT="${MCT_DJ_BRIDGE_PORT:-8010}"
DB_WAIT_S="${MCT_DB_WAIT_S:-60}"
SERVE_FRONTEND="${MCT_SERVE_FRONTEND:-1}"
DRY_RUN="${MCT_ENTRYPOINT_DRY_RUN:-0}"
RECORDING_DB="data/recordings.db"
FRONTEND_DIR="/Mocap/frontend/acquisition"

log() { echo "[start_rust_acquisition] $*"; }
die() { echo "[start_rust_acquisition] ERROR: $*" >&2; exit 2; }

if [ "$BRIDGE_PORT" = "8000" ]; then
    die "port 8000 belongs to the acquisition server; choose another MCT_DJ_BRIDGE_PORT"
fi

# 1. The shared working directory.
cd /

BRIDGE_CMD=(python3 -m multi_camera.backend.dj_bridge --host "$BRIDGE_HOST" --port "$BRIDGE_PORT")

if [ "$DRY_RUN" = "1" ]; then
    log "dry run: cwd=$(pwd)"
    log "1. MCT_PRODUCTION=1 MCT_DJ_STARTUP_SYNC=1 MCT_DJ_BRIDGE_URL=http://$BRIDGE_HOST:$BRIDGE_PORT $MCT_ACQ_BIN &"
    log "2. wait for /$RECORDING_DB (up to ${DB_WAIT_S}s)"
    log "3. ${BRIDGE_CMD[*]} &"
    log "4. frontend: $([ "$SERVE_FRONTEND" = "1" ] && echo "npm run serve in $FRONTEND_DIR" || echo "not served")"
    exit 0
fi

[ -x "$MCT_ACQ_BIN" ] || die "$MCT_ACQ_BIN is not an executable (set MCT_ACQ_BIN)"
mkdir -p data

SERVER_PID=""
BRIDGE_PID=""
FRONTEND_PID=""

stop_all() {
    # The server first: it stops a running trial and finalizes its files.
    for pid in "$SERVER_PID" "$BRIDGE_PID" "$FRONTEND_PID"; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
    for pid in "$SERVER_PID" "$BRIDGE_PID" "$FRONTEND_PID"; do
        [ -n "$pid" ] && wait "$pid" 2>/dev/null || true
    done
}
trap 'log "signal received, stopping"; stop_all; exit 143' TERM INT

wait_for_database() {
    local waited=0
    while [ ! -f "$RECORDING_DB" ]; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            wait "$SERVER_PID" || true
            die "mct-acq exited before creating /$RECORDING_DB"
        fi
        if [ "$waited" -ge "$((DB_WAIT_S * 10))" ]; then
            stop_all
            die "mct-acq did not create /$RECORDING_DB within ${DB_WAIT_S}s; the bridge is not started without it"
        fi
        sleep 0.1
        waited=$((waited + 1))
    done
}

# 2. The acquisition server (port 8000 only with MCT_PRODUCTION=1).
log "starting $MCT_ACQ_BIN in $(pwd)"
MCT_PRODUCTION=1 MCT_DJ_STARTUP_SYNC=1 MCT_DJ_BRIDGE_URL="http://$BRIDGE_HOST:$BRIDGE_PORT" "$MCT_ACQ_BIN" &
SERVER_PID=$!

wait_for_database
log "recording database: $(realpath "$RECORDING_DB")"

# 3. The DataJoint bridge, in the same directory.
log "starting the DJ bridge on $BRIDGE_HOST:$BRIDGE_PORT"
"${BRIDGE_CMD[@]}" &
BRIDGE_PID=$!

# 4. The frontend (same steps as start_acquisition_gui.sh), in a subshell so
#    that this shell stays in "/".
if [ "$SERVE_FRONTEND" = "1" ]; then
    (
        cd "$FRONTEND_DIR"
        # REACT_APP_* values get baked in at build time. The image was built with
        # defaults; rebuild only if the runtime env vars differ.
        ENV_FINGERPRINT="${REACT_APP_BASE_URL:-localhost}|${REACT_APP_TEST_MODE:-}"
        FINGERPRINT_FILE="build/.env-fingerprint"
        if [ ! -f "$FINGERPRINT_FILE" ] || [ "$(cat "$FINGERPRINT_FILE")" != "$ENV_FINGERPRINT" ]; then
            echo "Frontend env-var fingerprint changed — rebuilding bundle…"
            npm run build
            echo "$ENV_FINGERPRINT" > "$FINGERPRINT_FILE"
        fi
        exec npm run serve
    ) &
    FRONTEND_PID=$!
fi

# Exit when either backend process does.
set +e
wait -n "$SERVER_PID" "$BRIDGE_PID"
STATUS=$?
set -e
if kill -0 "$SERVER_PID" 2>/dev/null; then
    log "the DJ bridge exited with status $STATUS; stopping the server"
else
    log "mct-acq exited with status $STATUS; stopping the DJ bridge"
fi
stop_all
exit "$STATUS"
