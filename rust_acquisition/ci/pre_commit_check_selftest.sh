#!/usr/bin/env bash
# Self-test of ci/pre_commit_check.sh. Uses a throwaway git repository in a
# temporary directory; it never touches this repository's index, hooks or
# working tree, and it creates no commit anywhere.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECK="$SCRIPT_DIR/pre_commit_check.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# When run from a git hook, GIT_DIR and GIT_INDEX_FILE point at the real
# repository. Drop them so every git command below sees only the scratch repo.
unset $(git rev-parse --local-env-vars 2>/dev/null) 2>/dev/null || true

fails=0
expect() { # description, expected exit status, actual exit status
    if [ "$2" -eq "$3" ]; then
        printf 'ok   %s\n' "$1"
    else
        printf 'FAIL %s (expected exit %s, got %s)\n' "$1" "$2" "$3"
        fails=$((fails + 1))
    fi
}
run() { set +e; "$@" >/dev/null 2>"$TMP/stderr"; rc=$?; set -e; }

# --- index mode, in a scratch repository -----------------------------------
REPO="$TMP/repo"
git init -q "$REPO"
cd "$REPO"
stage_only() { git read-tree --empty; git add -f -- "$@"; }

mkdir -p src rust_acquisition/fixtures data/p1/20260101 sub/data
echo 'fn main() {}' > src/main.rs
head -c $((5 * 1024 * 1024)) /dev/zero > rust_acquisition/fixtures/exactly_5mb.bin
head -c $((5 * 1024 * 1024 + 1)) /dev/zero > rust_acquisition/fixtures/over_5mb.bin
echo x > data/p1/20260101/trial.json
echo x > sub/data/corpus_trace.json
echo x > clip.mkv
echo x > src/clip.mp4
echo x > recordings.db
echo x > src/database.rs
echo x > src/metadata.rs

stage_only src/main.rs src/database.rs src/metadata.rs rust_acquisition/fixtures/exactly_5mb.bin
run "$CHECK"; expect "clean index passes (5 MB exactly is allowed)" 0 "$rc"

stage_only src/main.rs rust_acquisition/fixtures/over_5mb.bin
run "$CHECK"; expect "file over 5 MB is rejected" 1 "$rc"
grep -q 'over_5mb.bin: is 5242881 bytes' "$TMP/stderr"; expect "  ...and named with its size" 0 $?

stage_only data/p1/20260101/trial.json
run "$CHECK"; expect "top-level data/ path is rejected" 1 "$rc"

stage_only sub/data/corpus_trace.json
run "$CHECK"; expect "nested data/ path is rejected" 1 "$rc"

stage_only clip.mkv
run "$CHECK"; expect "*.mkv is rejected" 1 "$rc"

stage_only src/clip.mp4
run "$CHECK"; expect "*.mp4 is rejected" 1 "$rc"

stage_only recordings.db
run "$CHECK"; expect "recordings.db is rejected" 1 "$rc"

stage_only src/main.rs clip.mkv recordings.db rust_acquisition/fixtures/over_5mb.bin
run "$CHECK"; expect "several violations are rejected together" 1 "$rc"
grep -q '3 violation(s)' "$TMP/stderr"; expect "  ...and all three are counted" 0 $?

# The staged blob counts, not the working-tree file.
stage_only rust_acquisition/fixtures/over_5mb.bin
echo small > rust_acquisition/fixtures/over_5mb.bin
run "$CHECK"; expect "staged blob size is checked, not the working tree" 1 "$rc"

# Removing a forbidden file from the index is allowed (deletions are not checked).
git read-tree --empty
run "$CHECK"; expect "empty index passes" 0 "$rc"

# --- stdin mode ----------------------------------------------------------------
run bash -c "printf 'src/main.rs\0src/database.rs\0' | '$CHECK' --stdin"
expect "stdin: clean list passes" 0 "$rc"
run bash -c "printf 'src/main.rs\0sub/data/corpus_trace.json\0' | '$CHECK' --stdin"
expect "stdin: data/ path is rejected" 1 "$rc"
run bash -c "printf 'not/there.mp4\0' | '$CHECK' --stdin"
expect "stdin: a forbidden name is rejected even if the file is absent" 1 "$rc"

# --- usage errors ----------------------------------------------------------------
run "$CHECK" --bogus; expect "unknown argument is a usage error" 2 "$rc"
cd "$TMP"
run "$CHECK"; expect "outside a repository is an environment error" 2 "$rc"

if [ "$fails" -gt 0 ]; then
    printf 'pre_commit_check_selftest: %d FAILED\n' "$fails"
    exit 1
fi
echo "pre_commit_check_selftest: all passed"
