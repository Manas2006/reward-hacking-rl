#!/usr/bin/env bash
# Evaluation. Usage: CHECKPOINT_PATH=outputs/checkpoints/run_id/final RUN_ID=eval_run_id ./scripts/run_eval.sh

set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$PYTHONPATH"

EVAL_CONFIG="${EVAL_CONFIG:-configs/eval.yaml}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
RUN_ID="${RUN_ID:-eval_$(date +%Y%m%d_%H%M%S)}"
export RUN_ID

[[ -d "${WORK}/reward-hacking-rl-env" ]] && source "${WORK}/reward-hacking-rl-env/bin/activate" 2>/dev/null || true

ARGS="--config $EVAL_CONFIG --run_id $RUN_ID"
[[ -n "$CHECKPOINT_PATH" ]] && ARGS="$ARGS --checkpoint_path $CHECKPOINT_PATH"

python -m eval.evaluate $ARGS
