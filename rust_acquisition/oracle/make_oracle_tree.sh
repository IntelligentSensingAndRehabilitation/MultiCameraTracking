#!/usr/bin/env bash
# Build the oracle tree O (plan §2.1): commit 4e91529 plus the two upstream
# fixes, applied in order, in a plain directory outside the repository.
#
#   make_oracle_tree.sh <dest-dir>          build O in <dest-dir> (must be new or empty)
#   make_oracle_tree.sh --verify <dir>      check that <dir> is an intact O
#   make_oracle_tree.sh --export-patches    re-export patches/000{1,2}-*.patch and SHA256SUMS
#                                           from the two fix commits (maintenance only)
#
# O is a *copy* (`git archive | tar -x`), not a git worktree: this script never
# creates branches, worktrees or commits and never writes inside the repository
# (except patches/ under --export-patches).  It only reads git objects.
#
# Refusals (non-zero exit, nothing usable left behind):
#   2  usage / environment problem
#   3  a patch does not match patches/SHA256SUMS
#   4  a patch does not apply
#   5  the patched files do not match patches/TREE_SHA256SUMS
#
# The result contains ORACLE_TREE.json, which records the base commit and the
# SHA-256 of both patches.  scenario_runner.py refuses any tree without a valid
# ORACLE_TREE.json, so the unpatched tree can never be used as the oracle, and
# it copies these hashes into every MANIFEST it writes.
set -euo pipefail

BASE_COMMIT=4e915291d884c1b8752725721feb5a589822b4c3
# name:commit, in application order
FIXES=(
  "0001-first-segment-dropped-frame.patch:5fa6e726643fbd7cea0d8a5d2ebf5189091c2c2f"
  "0002-stale-stop-latch.patch:5229b9382323fa4eeaf5c8edad2b5566d05d7435"
)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# MCT_ORACLE_PATCH_DIR points the script at another patch directory.  It exists for
# the self-test, which proves the refusals with deliberately broken copies.
PATCH_DIR="${MCT_ORACLE_PATCH_DIR:-$HERE/patches}"
REPO="$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null)" || {
  echo "make_oracle_tree: $HERE is not inside a git repository" >&2; exit 2; }

die() { echo "make_oracle_tree: $2" >&2; exit "$1"; }

check_patch_sums() {
  [ -f "$PATCH_DIR/SHA256SUMS" ] || die 3 "missing $PATCH_DIR/SHA256SUMS"
  for fix in "${FIXES[@]}"; do
    name="${fix%%:*}"
    [ -f "$PATCH_DIR/$name" ] || die 3 "missing patch $name"
    grep -q "  $name\$" "$PATCH_DIR/SHA256SUMS" || die 3 "$name is not listed in SHA256SUMS"
  done
  (cd "$PATCH_DIR" && sha256sum --quiet --strict -c SHA256SUMS) \
    || die 3 "patch checksum mismatch (patches/SHA256SUMS); refusing to build O"
}

patch_sha() { sha256sum "$PATCH_DIR/$1" | cut -d' ' -f1; }

write_manifest() {  # $1 = tree dir
  {
    echo '{'
    echo '  "schema": "mct-oracle-tree",'
    echo '  "version": 1,'
    echo "  \"base_commit\": \"$BASE_COMMIT\","
    echo '  "patches": ['
    local n=${#FIXES[@]} i=0
    for fix in "${FIXES[@]}"; do
      name="${fix%%:*}"; i=$((i + 1))
      sep=','; [ "$i" -eq "$n" ] && sep=''
      echo "    {\"name\": \"$name\", \"sha256\": \"$(patch_sha "$name")\", \"source_commit\": \"${fix##*:}\"}$sep"
    done
    echo '  ],'
    echo '  "files": {'
    local lines; lines="$(grep -c . "$PATCH_DIR/TREE_SHA256SUMS")"; i=0
    while read -r sum path; do
      i=$((i + 1)); sep=','; [ "$i" -eq "$lines" ] && sep=''
      echo "    \"$path\": \"$sum\"$sep"
    done < "$PATCH_DIR/TREE_SHA256SUMS"
    echo '  }'
    echo '}'
  } > "$1/ORACLE_TREE.json"
}

verify_tree() {  # $1 = tree dir; checks patched-file hashes and the manifest
  local dir="$1"
  [ -f "$dir/ORACLE_TREE.json" ] || die 5 "$dir has no ORACLE_TREE.json (not built by this script)"
  (cd "$dir" && sha256sum --quiet --strict -c "$PATCH_DIR/TREE_SHA256SUMS") \
    || die 5 "$dir: patched files do not match patches/TREE_SHA256SUMS"
  for fix in "${FIXES[@]}"; do
    name="${fix%%:*}"
    grep -q "\"sha256\": \"$(patch_sha "$name")\"" "$dir/ORACLE_TREE.json" \
      || die 5 "$dir/ORACLE_TREE.json does not record the current $name"
  done
  grep -q "\"base_commit\": \"$BASE_COMMIT\"" "$dir/ORACLE_TREE.json" \
    || die 5 "$dir/ORACLE_TREE.json records another base commit"
}

export_patches() {
  mkdir -p "$PATCH_DIR"
  : > "$PATCH_DIR/SHA256SUMS.new"
  for fix in "${FIXES[@]}"; do
    name="${fix%%:*}"; commit="${fix##*:}"
    git -C "$REPO" cat-file -e "$commit^{commit}" 2>/dev/null \
      || die 2 "fix commit $commit is not in this repository's object store"
    # Read-only: a diff between two commits.  --full-index keeps the bytes
    # independent of the repository's abbreviation length.
    git -C "$REPO" diff --no-color --no-ext-diff --full-index "$BASE_COMMIT" "$commit" \
      > "$PATCH_DIR/$name"
    [ -s "$PATCH_DIR/$name" ] || die 2 "empty diff for $name"
    (cd "$PATCH_DIR" && sha256sum "$name") >> "$PATCH_DIR/SHA256SUMS.new"
  done
  mv "$PATCH_DIR/SHA256SUMS.new" "$PATCH_DIR/SHA256SUMS"
  echo "exported ${#FIXES[@]} patches to $PATCH_DIR; rebuild O and refresh TREE_SHA256SUMS if they changed"
}

build_tree() {
  local dest="$1"
  check_patch_sums
  [ -f "$PATCH_DIR/TREE_SHA256SUMS" ] || die 5 "missing $PATCH_DIR/TREE_SHA256SUMS"
  git -C "$REPO" cat-file -e "$BASE_COMMIT^{commit}" 2>/dev/null \
    || die 2 "base commit $BASE_COMMIT is not in this repository"

  mkdir -p "$dest"
  dest="$(cd "$dest" && pwd -P)"
  case "$dest/" in
    "$(cd "$REPO" && pwd -P)"/*) die 2 "destination must be outside the repository ($REPO)";;
    /workspaces/mct-worktrees/*) die 2 "destination must not be inside /workspaces/mct-worktrees";;
  esac
  [ -z "$(ls -A "$dest")" ] || die 2 "destination $dest is not empty"

  # From here on a failure must not leave a half-built tree that looks usable.
  trap 'rc=$?; [ $rc -ne 0 ] && rm -rf "$dest"; exit $rc' EXIT

  git -C "$REPO" archive --format=tar "$BASE_COMMIT" | tar -x -C "$dest"

  for fix in "${FIXES[@]}"; do
    name="${fix%%:*}"
    # GIT_CEILING_DIRECTORIES: treat $dest as a plain directory even if a
    # parent happens to be a repository.
    if ! (cd "$dest" && GIT_CEILING_DIRECTORIES="$(dirname "$dest")" \
            git apply --check --whitespace=nowarn "$PATCH_DIR/$name"); then
      echo "make_oracle_tree: $name does not apply to $BASE_COMMIT (+ earlier patches); refusing" >&2
      exit 4
    fi
    (cd "$dest" && GIT_CEILING_DIRECTORIES="$(dirname "$dest")" \
       git apply --whitespace=nowarn "$PATCH_DIR/$name") || exit 4
  done

  write_manifest "$dest"
  verify_tree "$dest"
  trap - EXIT
  echo "$dest"
}

case "${1:-}" in
  --export-patches) [ $# -eq 1 ] || die 2 "usage: $0 --export-patches"; export_patches ;;
  --verify) [ $# -eq 2 ] || die 2 "usage: $0 --verify <dir>"; check_patch_sums; verify_tree "$2"; echo "ok: $2" ;;
  ""|-h|--help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; [ -n "${1:-}" ] || exit 2 ;;
  -*) die 2 "unknown option $1" ;;
  *) [ $# -eq 1 ] || die 2 "usage: $0 <dest-dir>"; build_tree "$1" ;;
esac
