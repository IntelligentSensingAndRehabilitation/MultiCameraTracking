#!/usr/bin/env bash
# Pre-commit check for the Rust acquisition work (plan §11 Conventions, step 1).
#
# Rejects a commit that would add
#   * a file larger than 5 MB, or
#   * a path under a `data/` directory, or a `*.mkv`, `*.mp4` or `recordings.db`
#     file.
# Recordings, the acquisition database and everything from /data (the PHI corpus,
# traces of corpus files, hardware run outputs) must never enter the repository.
#
# Usage:
#   ci/pre_commit_check.sh            check the files staged in the git index
#   ci/pre_commit_check.sh --stdin    check NUL-separated paths read from stdin
#                                     (relative to the current directory)
#
# Install as a hook with `make -C rust_acquisition install-hooks` (done by the
# integrator once local commits are approved, D19). The script only reads: it
# never changes the index or the working tree.
#
# Exit status: 0 clean, 1 at least one violation, 2 usage or environment error.
set -euo pipefail

MAX_BYTES=$((5 * 1024 * 1024))

usage() { sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

mode=index
case "${1:-}" in
    "") ;;
    --stdin) mode=stdin ;;
    -h | --help) usage; exit 0 ;;
    *) echo "pre_commit_check: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || { echo "pre_commit_check: too many arguments" >&2; exit 2; }

# Why a path is forbidden, or nothing if it is allowed.
forbidden_reason() {
    local path="$1" base="${1##*/}"
    case "/$path" in
        */data/*) echo "is under a data/ directory"; return ;;
    esac
    case "$base" in
        *.mkv | *.MKV) echo "is an MKV recording" ;;
        *.mp4 | *.MP4) echo "is an MP4 recording" ;;
        recordings.db) echo "is the acquisition database" ;;
    esac
}

violations=0
report() { printf 'pre_commit_check: REJECTED %s: %s\n' "$1" "$2" >&2; violations=$((violations + 1)); }

check_path() {
    # $1 path as git reports it, $2 size in bytes (empty if unknown)
    local path="$1" size="${2:-}" reason
    reason="$(forbidden_reason "$path")"
    [ -z "$reason" ] || report "$path" "$reason"
    if [ -n "$size" ] && [ "$size" -gt "$MAX_BYTES" ]; then
        report "$path" "is $size bytes, over the 5 MB limit"
    fi
}

if [ "$mode" = stdin ]; then
    while IFS= read -r -d '' path; do
        [ -n "$path" ] || continue
        size=""
        if [ -f "$path" ]; then size="$(stat -c %s -- "$path")"; fi
        check_path "$path" "$size"
    done
else
    git rev-parse --git-dir >/dev/null 2>&1 || {
        echo "pre_commit_check: not inside a git repository" >&2
        exit 2
    }
    # Added, copied, modified and renamed entries; the size is that of the
    # staged blob, which is what the commit would store.
    while IFS= read -r -d '' path; do
        size="$(git cat-file -s ":$path" 2>/dev/null || true)"
        check_path "$path" "$size"
    done < <(git diff --cached --name-only --diff-filter=ACMR -z)
fi

if [ "$violations" -gt 0 ]; then
    printf 'pre_commit_check: %d violation(s). Nothing from /data, no recordings, no file over 5 MB.\n' \
        "$violations" >&2
    exit 1
fi
exit 0
