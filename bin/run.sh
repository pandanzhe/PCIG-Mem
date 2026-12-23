#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

usage() {
    echo 'Usage: bin/run.sh {plan|preflight|smoke|pilot|curve|compare|test} [--literature|--core|--wording] [options]'
    echo 'Example: MODEL=/path/to/model GPUS=0 SEEDS="17 27 37" bin/run.sh plan --literature'
}
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    plan) stage=compare; extra=(--plan) ;;
    preflight|smoke|pilot|curve|compare|test) stage=$1; extra=() ;;
    *) usage >&2; exit 2 ;;
esac
shift
read -r -a seeds <<< "$SEEDS"
options=(--root "$RESULT_ROOT" --gpus "$GPUS" --seeds "${seeds[@]}" --max-tokens "$MAX_TOKENS" --batch "$BATCH")
case "$LOW_VRAM" in
    1) options+=(--low-vram) ;;
    0) ;;
    *) echo "LOW_VRAM must be 0 or 1" >&2; exit 2 ;;
esac
# A dry run should work without weights, CUDA or output directories.
if [[ ${#extra[@]} -eq 0 && " $* " != *" --plan "* ]]; then
    log_session "$RESULT_ROOT/_sessions" "$stage"
fi
"$PYTHON_BIN" -m scr.run "$stage" "$MODEL" "${options[@]}" "${extra[@]}" "$@"
