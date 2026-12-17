#!/usr/bin/env bash
# Launcher for the folded-sweep study. Use the environment in which the repository is installed
# (pip install -r requirements-lock.txt ... && pip install -e . --no-deps), then e.g.
#   bash studies/folded_sweep/code/run.sh studies/folded_sweep/code/driver.py
# Scripts find the repository through S3L_REPO (default: two levels above studies/folded_sweep).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
S3L_REPO="${S3L_REPO:-$(cd "$HERE/../.." && pwd)}"
if command -v cygpath >/dev/null 2>&1; then S3L_REPO="$(cygpath -m "$S3L_REPO")"; fi
export S3L_REPO
export PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8
exec "${PYTHON:-python}" -B "$@"
