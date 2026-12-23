#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
case "${1:-basic}" in
    basic|full) ;;
    *) echo 'Usage: bin/check.sh [basic|full]' >&2; exit 2 ;;
esac
log_session "$ROOT/results/_checks" "check-${1:-basic}"
"$PYTHON_BIN" -m scr.inputs.data_sync check
for module in inputs.ready inputs.wording checks.review; do
    "$PYTHON_BIN" -m "scr.$module"
done
if [[ ${1:-basic} == full ]]; then
    for module in test_runtime check_external verify probe gradient_audit; do
        "$PYTHON_BIN" -m "scr.checks.$module"
    done
fi
echo PASSED
