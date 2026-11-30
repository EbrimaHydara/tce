#!/usr/bin/env bash
set -euo pipefail

DRY_RUN=0
VERBOSE=0
COMMIT_MESSAGE="TCE implementation update"
MATCH_COUNT=0

usage() {
  cat <<'USAGE'
Usage: scripts/commit.sh [--message|-m "commit message"] [--dry-run|-n] [--verbose|-v] [--help|-h]

Run from anywhere inside the TCE repository:
  ./scripts/commit.sh

This script:
  1. Cleans common runtime/cache/junk artifacts from the TCE repository tree.
  2. Protects/prunes the local UCA dataset, derived clips, and model checkpoint contents.
  3. Runs git add, commit, and push.
  4. Writes a Git archive ZIP outside the repository root as ../tce.zip.

The archive contains the committed Git-tracked repository state only.
USAGE
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run|-n)
      DRY_RUN=1
      shift
      ;;
    --verbose|-v)
      VERBOSE=1
      shift
      ;;
    --message|-m)
      if [ "$#" -lt 2 ]; then
        echo "Error: --message requires a value." >&2
        usage >&2
        exit 1
      fi
      COMMIT_MESSAGE="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

[ "$VERBOSE" -eq 1 ] && set -x

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "Error: not inside a Git repository." >&2
  exit 1
}

ROOT_MARKERS=(
  ".git"
  "README.md"
  "configs/tce.yaml"
  "docs/TCE-Research.md"
  "docs/TCE-System.md"
  "cli/main.py"
  "data/metadata"
  "scripts"
)

for marker in "${ROOT_MARKERS[@]}"; do
  if [ ! -e "$ROOT/$marker" ]; then
    echo "Error: refusing to run because the TCE root marker is missing:" >&2
    echo "  $ROOT/$marker" >&2
    exit 1
  fi
done

cd -- "$ROOT"

ZIP_PATH="$(cd -- "$ROOT/.." && pwd)/tce.zip"

DIR_PATTERNS=(
  "__pycache__"
  ".pytest_cache"
  ".mypy_cache"
  ".ruff_cache"
  ".nox"
  ".tox"
  ".hypothesis"
  ".ipynb_checkpoints"
  ".cache"
  ".eggs"
  "htmlcov"
)

FILE_PATTERNS=(
  ".coverage"
  ".DS_Store"
)

remove_path() {
  local path="$1"
  MATCH_COUNT=$((MATCH_COUNT + 1))

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] would remove: $path"
  else
    echo "Removing: $path"
    rm -rf -- "$path"
  fi
}

find_matches() {
  find . \
    \( \
      -path './.git' -o \
      -path './.venv' -o \
      -path './venv' -o \
      -path './env' -o \
      -path './.env' -o \
      -path './node_modules' -o \
      -path './data/dataset/uca' -o \
      -path './data/clips' -o \
      -path './models/generators/mistral/checkpoint' -o \
      -path './models/evaluators/qwen/checkpoint' -o \
      -path './models/evaluators/internvl/checkpoint' -o \
      -path './models/evaluators/llava/checkpoint' \
    \) -prune -o \
    "$@"
}

find_staging_matches() {
  find . \
    \( \
      -path './.git' -o \
      -path './.venv' -o \
      -path './venv' -o \
      -path './env' -o \
      -path './.env' -o \
      -path './node_modules' -o \
      -path './data/dataset/uca' -o \
      -path './data/clips' -o \
      -path './models/generators/mistral/checkpoint' -o \
      -path './models/evaluators/qwen/checkpoint' -o \
      -path './models/evaluators/internvl/checkpoint' -o \
      -path './models/evaluators/llava/checkpoint' \
    \) -prune -o \
    -type d -name '.staging' -print
}

clean_repo() {
  echo "TCE repo cleanup starting in: $(pwd)"

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "Dry-run mode enabled. Git commit, push, and archive steps will be skipped."
  fi

  [ "$VERBOSE" -eq 1 ] && echo "Checking dir pattern: .staging"
  while IFS= read -r path; do
    [ -n "$path" ] || continue
    remove_path "$path"
  done < <(find_staging_matches)

  local pattern

  for pattern in "${DIR_PATTERNS[@]}"; do
    [ "$VERBOSE" -eq 1 ] && echo "Checking dir pattern: $pattern"
    while IFS= read -r path; do
      [ -n "$path" ] || continue
      remove_path "$path"
    done < <(find_matches -type d -name "$pattern" -print)
  done

  for pattern in "${FILE_PATTERNS[@]}"; do
    [ "$VERBOSE" -eq 1 ] && echo "Checking file pattern: $pattern"
    while IFS= read -r path; do
      [ -n "$path" ] || continue
      remove_path "$path"
    done < <(find_matches -type f -name "$pattern" -print)
  done

  for pattern in '*.egg-info' '*.pyc' '*.pyo' '*.pyd' '*.log' '*.tmp' '*.swp' '*.swo' '.coverage.*'; do
    [ "$VERBOSE" -eq 1 ] && echo "Checking wildcard file/dir pattern: $pattern"
    while IFS= read -r path; do
      [ -n "$path" ] || continue
      remove_path "$path"
    done < <(find_matches \( -type d -o -type f \) -name "$pattern" -print)
  done

  if [ "$MATCH_COUNT" -eq 0 ]; then
    echo "No matching residues found."
  fi

  echo "Cleanup complete."
}

commit_push_archive() {
  echo "Adding repository changes..."
  git add -A

  if git diff --cached --quiet; then
    echo "No staged changes to commit."
  else
    echo "Committing changes..."
    git commit -m "$COMMIT_MESSAGE"
  fi

  echo "Pushing to GitHub remote..."
  git push

  echo "Creating repository archive: $ZIP_PATH"
  rm -f -- "$ZIP_PATH"
  git archive --format=zip --output="$ZIP_PATH" HEAD

  echo "TCE commit workflow complete."
  echo "Archive: $ZIP_PATH"
}

clean_repo

if [ "$DRY_RUN" -eq 1 ]; then
  echo "Dry-run complete. Git commit, push, and archive were not run."
  exit 0
fi

commit_push_archive
