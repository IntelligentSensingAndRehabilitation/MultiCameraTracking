#!/usr/bin/env bash
# Download the FLIR Spinnaker SDK into docker/flir/, which docker/Dockerfile
# copies into the acquisition image.
#
#   ./download_flir.sh          Replace docker/flir/ with a fresh download.
#   ./download_flir.sh --check  Exit 0 if docker/flir/ holds a usable SDK,
#                               1 otherwise. Downloads nothing.
#
# Every download run replaces docker/flir/ entirely; do not put other files
# there. The new SDK is fetched and extracted into a staging directory first,
# and docker/flir/ is only replaced once that has succeeded, so a failed
# download leaves the previous SDK in place.
#
# The SDK packages are always extracted to docker/flir/spinnaker/, so changing
# the SDK version only requires editing the variables below.

set -euo pipefail

SPINNAKER_VERSION="4.2.0.46"
SDK_URL="https://flir.netx.net/file/asset/68771/original/attachment"
PYTHON_URL="https://flir.netx.net/file/asset/68770/original/attachment"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLIR_DIR="$SCRIPT_DIR/flir"

# A usable SDK has the Debian packages in spinnaker/ and the PySpin wheel at
# the top level, matching the two COPY lines in docker/Dockerfile.
sdk_is_complete() {
    local dir="$1"
    compgen -G "$dir/spinnaker/*.deb" > /dev/null && compgen -G "$dir/*.whl" > /dev/null
}

if [ "${1:-}" = "--check" ]; then
    sdk_is_complete "$FLIR_DIR"
    exit
fi

staging="$(mktemp -d "$SCRIPT_DIR/.flir-download.XXXXXX")"
trap 'rm -rf "$staging"' EXIT

echo "Downloading FLIR Spinnaker SDK $SPINNAKER_VERSION..."
wget -O "$staging/sdk.tar.gz" "$SDK_URL"
wget -O "$staging/python.tar.gz" "$PYTHON_URL"

tar -xzf "$staging/sdk.tar.gz" -C "$staging"
tar -xzf "$staging/python.tar.gz" -C "$staging"
rm "$staging/sdk.tar.gz" "$staging/python.tar.gz"
mv "$staging/spinnaker-$SPINNAKER_VERSION-amd64" "$staging/spinnaker"

if ! sdk_is_complete "$staging"; then
    echo "ERROR: The downloaded archives did not contain the expected Spinnaker" >&2
    echo "packages and PySpin wheel. docker/flir/ was left unchanged." >&2
    exit 1
fi

chmod 755 "$staging"
rm -rf "$FLIR_DIR"
mv "$staging" "$FLIR_DIR"
echo "FLIR Spinnaker SDK $SPINNAKER_VERSION is ready in $FLIR_DIR"
