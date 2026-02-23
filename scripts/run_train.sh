#!/usr/bin/env bash
# Full training. Usage: REWARD_CONFIG=configs/reward_binary.yaml RUN_ID=binary_001 ./scripts/run_train.sh

set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$PYTHONPATH"

CONFIG="${REWARD_CONFIG:-configs/reward_binary.yaml}"
RUN_ID="${RUN_ID:-train_$(date +%Y%m%d_%H%M%S)}"
export RUN_ID

[[ -d "${WORK}/reward-hacking-rl-env" ]] && source "${WORK}/reward-hacking-rl-env/bin/activate" 2>/dev/null || true

python -m rl.ppo_train --config "$CONFIG" --run_id "$RUN_ID"
