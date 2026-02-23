#!/bin/bash
#SBATCH -J rl-sanity
#SBATCH -A OTH24028
#SBATCH -o outputs/runs/sanity_%j.out
#SBATCH -e outputs/runs/sanity_%j.err
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 01:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=$USER@utexas.edu

# Sanity run: 10 tasks, 50 PPO steps. Uses ~1 node-hour; keep small to save SUs.
# To change partition: e.g. -p gpu-a100 (if available on Lonestar6)

set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p outputs/runs

# Prefer env in $WORK
WORK="${WORK:-$HOME}"
ENV_DIR="${WORK}/reward-hacking-rl-env"
if [[ -d "$ENV_DIR" ]]; then
  source "$ENV_DIR/bin/activate" 2>/dev/null || conda activate "$ENV_DIR"
fi

export RUN_ID="sanity_${SLURM_JOB_ID}"
export PYTHONPATH="$REPO_ROOT/src:$PYTHONPATH"

python -m rl.ppo_train --config configs/sanity.yaml --run_id "$RUN_ID"
