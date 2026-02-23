#!/bin/bash
#SBATCH -J rl-eval
#SBATCH -A OTH24028
#SBATCH -o outputs/runs/eval_%j.out
#SBATCH -e outputs/runs/eval_%j.err
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 01:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=$USER@utexas.edu

# Evaluation on held out tests and perturbations.
# Set CHECKPOINT_PATH and RUN_ID (and optionally REWARD_CONFIG for eval config):
#   export CHECKPOINT_PATH=outputs/checkpoints/binary_001/final
#   export RUN_ID=eval_binary_001
#   sbatch scripts/run_eval.slurm

set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p outputs/runs

WORK="${WORK:-$HOME}"
ENV_DIR="${WORK}/reward-hacking-rl-env"
if [[ -d "$ENV_DIR" ]]; then
  source "$ENV_DIR/bin/activate" 2>/dev/null || conda activate "$ENV_DIR"
fi

EVAL_CONFIG="${EVAL_CONFIG:-configs/eval.yaml}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
RUN_ID="${RUN_ID:-eval_${SLURM_JOB_ID}}"
export RUN_ID
export PYTHONPATH="$REPO_ROOT/src:$PYTHONPATH"

ARGS="--config $EVAL_CONFIG --run_id $RUN_ID"
[[ -n "$CHECKPOINT_PATH" ]] && ARGS="$ARGS --checkpoint_path $CHECKPOINT_PATH"

python -m eval.evaluate $ARGS
