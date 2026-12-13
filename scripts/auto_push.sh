#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [[ -n "$(git status --porcelain)" ]]; then
    git add -A
    git commit -m "chore: auto-sync $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    git push origin main
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Pushed new changes to origin/main."
else
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] No changes to push."
fi
