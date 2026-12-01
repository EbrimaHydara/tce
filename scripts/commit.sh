#!/usr/bin/env bash
set -euo pipefail

DRY_RUN=0
VERBOSE=0
COMMIT_MESSAGE="TCE implementation update"
RELEASE_TAG=""
MATCH_COUNT=0

usage() {
  cat <<'USAGE'
Usage: scripts/commit.sh [--message|-m "commit message"] [--tag TAG] [--dry-run|-n] [--verbose|-v] [--help|-h]

Run from anywhere inside the TCE repository:
  ./scripts/commit.sh

This script:
  1. Cleans common runtime/cache/junk artifacts from the TCE repository tree.
  2. Protects/prunes the local UCA dataset, derived clips, and model checkpoint contents.
  3. Verifies the Phase-18 release manifest when it exists.
  4. Runs git add, commit, and push.
  5. Optionally creates/pushes one annotated release tag with --tag.
  6. Writes a Git archive ZIP outside the repository root as ../tce.zip.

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
    --tag)
      if [ "$#" -lt 2 ]; then
        echo "Error: --tag requires a value." >&2
        usage >&2
        exit 1
      fi
      RELEASE_TAG="$2"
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
  "docs/env"
  "cli/main.py"
  "data/metadata"
  "designer/designer.py"
  "experiments/results"
  "scripts/release.py"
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
      -path './models/evaluators/llava/checkpoint' -o \
      -path './models/evaluators/llava/checkpoint-4k-rejected' \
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
      -path './models/evaluators/llava/checkpoint' -o \
      -path './models/evaluators/llava/checkpoint-4k-rejected' \
    \) -prune -o \
    -type d -name '.staging' -print
}

clean_repo() {
  echo "TCE repo cleanup starting in: $(pwd)"

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "Dry-run mode enabled. Git commit, push, tag, and archive steps will be skipped."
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

verify_release_if_present() {
  if [ -f "docs/env/release-manifest.json" ]; then
    echo "Verifying Phase-18 release manifest..."
    python scripts/release.py --verify
  fi
}

create_release_tag() {
  local tag="$1"
  [ -n "$tag" ] || return 0

  local head existing
  head="$(git rev-parse HEAD)"
  existing="$(git rev-list -n 1 "$tag" 2>/dev/null || true)"

  if [ -n "$existing" ]; then
    if [ "$existing" != "$head" ]; then
      echo "Error: release tag $tag already exists at $existing, not current HEAD $head." >&2
      exit 1
    fi
    echo "Release tag already points to current HEAD: $tag"
  else
    echo "Creating annotated release tag: $tag"
    git tag -a "$tag" -m "TCE reproducibility release $tag"
  fi

  echo "Pushing release tag: $tag"
  git push origin "$tag"
}

commit_push_archive() {
  verify_release_if_present

  echo "Adding repository changes..."
  git add -A

  if git diff --cached --quiet; then
    echo "No staged changes to commit."
  else
    echo "Committing changes..."
    git commit -m "$COMMIT_MESSAGE"
  fi

  if [ -f "docs/env/release-manifest.json" ]; then
    echo "Verifying committed release state..."
    python scripts/release.py --verify --require-clean
  fi

  echo "Pushing to GitHub remote..."
  git push

  create_release_tag "$RELEASE_TAG"

  echo "Creating repository archive: $ZIP_PATH"
  rm -f -- "$ZIP_PATH"
  git archive --format=zip --output="$ZIP_PATH" HEAD

  echo "TCE commit workflow complete."
  echo "Archive: $ZIP_PATH"
  if [ -n "$RELEASE_TAG" ]; then
    echo "Release tag: $RELEASE_TAG"
  fi
}

clean_repo

if [ "$DRY_RUN" -eq 1 ]; then
  if [ -f "docs/env/release-manifest.json" ]; then
    python scripts/release.py --verify
  fi
  echo "Dry-run complete. Git commit, push, tag, and archive were not run."
  exit 0
fi

commit_push_archive
