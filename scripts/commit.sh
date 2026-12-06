#!/usr/bin/env bash
set -euo pipefail

COMMIT_MESSAGE="TCE implementation update"

if [ "$#" -ne 0 ]; then
  echo "Usage: ./scripts/commit.sh" >&2
  exit 2
fi

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "Error: not inside a Git repository." >&2
  exit 1
}
cd -- "$ROOT"

ZIP_PATH="$HOME/tce.zip"

# Never traverse or modify large/local assets during cleanup.
PRUNE=(
  -path './.git'
  -o -path './.venv'
  -o -path './venv'
  -o -path './env'
  -o -path './.env'
  -o -path './node_modules'
  -o -path './experiments/results'
  -o -path './data/generated'
  -o -path './designer/diagrams'
  -o -path './data/dataset/uca/UCF_Crimes/UCF_Crimes/Videos'
  -o -path './models/generators/mistral/checkpoint'
  -o -path './models/evaluators/qwen3/checkpoint'
  -o -path './models/evaluators/internvl35/checkpoint'
)

remove_matches() {
  find . \( "${PRUNE[@]}" \) -prune -o "$@" -print0 \
    | while IFS= read -r -d '' path; do
        echo "Removing: $path"
        rm -rf -- "$path"
      done
}

echo "TCE repository: $ROOT"
echo "Cleaning local development residue..."

remove_matches -type d \( \
  -name '__pycache__' -o \
  -name '.pytest_cache' -o \
  -name '.mypy_cache' -o \
  -name '.ruff_cache' -o \
  -name '.nox' -o \
  -name '.tox' -o \
  -name '.hypothesis' -o \
  -name '.ipynb_checkpoints' -o \
  -name '.cache' -o \
  -name '.eggs' -o \
  -name 'htmlcov' -o \
  -name '.staging' -o \
  -name '*.egg-info' \
\)

remove_matches -type f \( \
  -name '*.pyc' -o \
  -name '*.pyo' -o \
  -name '*.pyd' -o \
  -name '*.log' -o \
  -name '*.tmp' -o \
  -name '*.swp' -o \
  -name '*.swo' -o \
  -name '.coverage' -o \
  -name '.coverage.*' -o \
  -name '.DS_Store' \
\)

echo
echo "Repository status before commit:"
git status --short

echo
echo "Staging repository changes..."
git add -A

# Hard safety gate: large local assets must never be staged, even if ignore rules regress.
while IFS= read -r -d '' staged; do
  case "$staged" in
    data/dataset/uca/UCF_Crimes/UCF_Crimes/Videos/*|\
    models/generators/mistral/checkpoint/*|\
    models/evaluators/qwen3/checkpoint/*|\
    models/evaluators/internvl35/checkpoint/*)
      if [ "${staged##*/}" != ".gitkeep" ]; then
        echo "Error: refusing to commit protected local asset: $staged" >&2
        git restore --staged -- "$staged" 2>/dev/null || true
        exit 1
      fi
      ;;
  esac
done < <(git diff --cached --name-only -z)

if git diff --cached --quiet; then
  echo "No staged changes to commit."
else
  echo "Committing changes..."
  git commit -m "$COMMIT_MESSAGE"
fi

echo
echo "Pushing current branch to its configured remote..."
git push

echo
echo "Creating committed repository archive: $ZIP_PATH"
rm -f -- "$ZIP_PATH"
git archive --format=zip --prefix=tce/ --output="$ZIP_PATH" HEAD

echo
echo "TCE commit workflow complete."
echo "Archive: $ZIP_PATH"
ls -lh "$ZIP_PATH"
