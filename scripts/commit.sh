#!/usr/bin/env bash
set -euo pipefail

MESSAGE="TCE implementation update"
PUSH=0

usage() {
  cat <<'EOF'
Usage: scripts/commit.sh [-m "message"] [--push]

Cleans common local residues, stages repository changes, commits when needed,
optionally pushes, and always creates ~/tce.zip from the committed Git state.

The archive contains Git-tracked files only. Local datasets, model weights,
runtime results, caches, and other ignored files are not included.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    -m|--message)
      MESSAGE="${2:?missing commit message}"
      shift 2
      ;;
    --push)
      PUSH=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "Not inside a Git repository." >&2
  exit 1
}

cd "$ROOT"

ZIP_PATH="$(cd "$ROOT/.." && pwd)/tce.zip"

echo "TCE repository: $ROOT"

# Clean ordinary local development residue only.
find . \
  -type d \
  \( \
    -name __pycache__ \
    -o -name .pytest_cache \
    -o -name .mypy_cache \
    -o -name .ruff_cache \
  \) \
  -not -path './.git/*' \
  -prune \
  -exec rm -rf {} + \
  2>/dev/null || true

find . \
  -type f \
  \( \
    -name '*.pyc' \
    -o -name '*.pyo' \
    -o -name '*.log' \
    -o -name '*.tmp' \
  \) \
  -not -path './.git/*' \
  -delete \
  2>/dev/null || true

echo
echo "Repository status:"
git status --short

echo
echo "Staging changes..."
git add -A

if git diff --cached --quiet; then
  echo "No staged changes to commit."
else
  echo "Committing changes..."
  git commit -m "$MESSAGE"
fi

if [ "$PUSH" -eq 1 ]; then
  echo
  echo "Pushing to remote..."
  git push
fi

echo
echo "Creating archive: $ZIP_PATH"
rm -f -- "$ZIP_PATH"

git archive \
  --format=zip \
  --prefix=tce/ \
  --output="$ZIP_PATH" \
  HEAD

echo
echo "TCE commit workflow complete."
echo "Archive: $ZIP_PATH"
ls -lh "$ZIP_PATH"