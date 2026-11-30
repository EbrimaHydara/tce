#!/usr/bin/env bash
set -euo pipefail

DRY_RUN=0
VERBOSE=0
PUSH=0
ARCHIVE=0
MESSAGE="TCE implementation update"

usage() {
  cat <<'EOF'
Usage: scripts/commit.sh [options]

Options:
  -m, --message TEXT   Commit message.
      --dry-run        Show cleanup/staging/commit actions without changing files.
      --verbose        Print commands as they execute.
      --push           Push the current branch after committing.
      --archive        Write ../tce.zip from committed HEAD using git archive.
  -h, --help           Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -m|--message)
      [[ $# -ge 2 ]] || { echo "Missing commit message." >&2; exit 2; }
      MESSAGE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --verbose) VERBOSE=1; shift ;;
    --push) PUSH=1; shift ;;
    --archive) ARCHIVE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "$VERBOSE" -eq 1 ]] && set -x

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "Not inside a Git repository." >&2
  exit 1
}
cd "$ROOT"

for marker in README.md configs/tce.yaml docs/TCE-System.md cli/main.py; do
  [[ -e "$marker" ]] || {
    echo "Refusing to run: expected TCE root marker missing: $marker" >&2
    exit 1
  }
done

cleanup_candidates() {
  find "$ROOT" \
    \( -path "$ROOT/.git" \
       -o -path "$ROOT/data/dataset/uca" \
       -o -path "$ROOT/data/clips" \
       -o -path "$ROOT/models/generators/mistral/checkpoint" \
       -o -path "$ROOT/models/evaluators/qwen/checkpoint" \
       -o -path "$ROOT/models/evaluators/internvl/checkpoint" \
       -o -path "$ROOT/models/evaluators/llava/checkpoint" \) -prune \
    -o \( -type d \( -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache -o -name .ruff_cache \) \
         -o -type f \( -name '*.pyc' -o -name '*.pyo' \) \) -print
}

mapfile -t JUNK < <(cleanup_candidates)
if [[ ${#JUNK[@]} -gt 0 ]]; then
  printf 'Safe cleanup candidates:\n'
  printf '  %s\n' "${JUNK[@]}"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    for path in "${JUNK[@]}"; do
      rm -rf -- "$path"
    done
  fi
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo
  echo "[dry-run] git status --short"
  git status --short
  echo "[dry-run] git add -A"
  echo "[dry-run] git commit -m \"$MESSAGE\" (only if staged changes exist)"
  [[ "$PUSH" -eq 1 ]] && echo "[dry-run] git push"
  [[ "$ARCHIVE" -eq 1 ]] && echo "[dry-run] git archive --format=zip --output=\"$ROOT/../tce.zip\" HEAD"
  exit 0
fi

git add -A

if git diff --cached --quiet; then
  echo "No staged changes to commit."
else
  git commit -m "$MESSAGE"
fi

if [[ "$PUSH" -eq 1 ]]; then
  git push
fi

if [[ "$ARCHIVE" -eq 1 ]]; then
  git archive --format=zip --output="$ROOT/../tce.zip" HEAD
  echo "Archive written to: $ROOT/../tce.zip"
fi
