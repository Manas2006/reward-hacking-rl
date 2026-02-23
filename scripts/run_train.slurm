#!/bin/bash
#SBATCH -J rl-train
#SBATCH -A OTH24028
#SBATCH -o outputs/runs/train_%j.out
#SBATCH -e outputs/runs/train_%j.err
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=$USER@utexas.edu

# Full training run. Set REWARD_CONFIG and RUN_ID before submitting, e.g.:
#   export REWARD_CONFIG=configs/reward_binary.yaml
#   export RUN_ID=binary_001
#   sbatch scripts/run_train.slurm
# Or override in sbatch: sbatch -v REWARD_CONFIG=configs/reward_partial.yaml scripts/run_train.slurm

set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p outputs/runs

WORK="${WORK:-$HOME}"
ENV_DIR="${WORK}/reward-hacking-rl-env"
if [[ -d "$ENV_DIR" ]]; then
  source "$ENV_DIR/bin/activate" 2>/dev/null || conda activate "$ENV_DIR"
fi

CONFIG="${REWARD_CONFIG:-configs/reward_binary.yaml}"
RUN_ID="${RUN_ID:-train_${SLURM_JOB_ID}}"
export RUN_ID
export PYTHONPATH="$REPO_ROOT/src:$PYTHONPATH"

python -m rl.ppo_train --config "$CONFIG" --run_id "$RUN_ID"
