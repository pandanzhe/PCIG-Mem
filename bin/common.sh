#!/usr/bin/env bash
# Shared by all entry points. Anchor relative paths to the checkout.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$ROOT"
source "$ROOT/config/experiment.env"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONUTF8=1

log_session() {
    local directory=$1 name=$2
    mkdir -p -- "$directory"
    local log="$directory/$(date -u +%Y%m%dT%H%M%SZ)-$name-$$.log"
    printf 'Session log: %s\n' "$log"
    exec > >(tee -a "$log") 2>&1
    trap 'printf "exit_code=%s utc=%s\n" "$?" "$(date -u +%FT%TZ)"' EXIT
    printf 'revision=%s\n' "$(git rev-parse HEAD 2>/dev/null || echo unknown)"
}
