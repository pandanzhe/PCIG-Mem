#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
log_session "$RESULT_ROOT/_sessions" report
"$PYTHON_BIN" -m scr.evaluation.report "$RESULT_ROOT" --model "$MODEL" "$@"
