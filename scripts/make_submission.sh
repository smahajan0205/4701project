#!/usr/bin/env bash
# Milestone 5b: zip the committed code (no venv, logs, results, or caches).
#   scripts/make_submission.sh                 # -> submission/4701project_code.zip
#   scripts/make_submission.sh out/code.zip
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-submission/4701project_code.zip}
mkdir -p "$(dirname "$out")"
git archive --format=zip --prefix=4701project/ -o "$out" HEAD
echo "wrote $out ($(du -h "$out" | cut -f1)) from commit $(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain)" ]; then
  echo "warning: there are uncommitted changes; they are NOT in the zip"
fi
