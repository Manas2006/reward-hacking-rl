#!/usr/bin/env bash
# Run sanity experiment locally (or on a single node). For Slurm use run_sanity.slurm.

set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src:$PYTHONPATH"
export RUN_ID="${RUN_ID:-sanity_local}"

# Activate env if present
WORK="${WORK:-$HOME}"
ENV_DIR="${WORK}/reward-hacking-rl-env"
[[ -d "$ENV_DIR" ]] && source "$ENV_DIR/bin/activate" 2>/dev/null || true

python -m rl.ppo_train --config configs/sanity.yaml --run_id "$RUN_ID"
