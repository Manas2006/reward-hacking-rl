#!/usr/bin/env bash
# Setup for TACC Lonestar6. Run once from the repo root on a login or compute node.
# Store env in $WORK; use $SCRATCH for outputs to save quota.

set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Prefer conda in $WORK so it persists and doesn't use home quota
WORK="${WORK:-$HOME}"
SCRATCH="${SCRATCH:-/tmp}"
ENV_DIR="${WORK}/reward-hacking-rl-env"
mkdir -p "$ENV_DIR" "$SCRATCH"

# Load modules (Lonestar6)
module purge 2>/dev/null || true
module load python3/3.10 2>/dev/null || true
module load cuda/11.8 2>/dev/null || true

# Conda: create env in $WORK if conda available
if command -v conda &>/dev/null; then
  conda create -y -p "$ENV_DIR" python=3.10
  source "$(dirname "$(command -v conda)")/../etc/profile.d/conda.sh"
  conda activate "$ENV_DIR"
else
  python3 -m venv "$ENV_DIR"
  source "$ENV_DIR/bin/activate"
fi

# Upgrade pip and install project
pip install --upgrade pip
pip install -e ".[wandb]" 2>/dev/null || pip install -e .

# Verify
python -c "
import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
import transformers; print('Transformers:', transformers.__version__)
"
echo "Setup done. Activate with: source $ENV_DIR/bin/activate (or conda activate $ENV_DIR)"
echo "Use SCRATCH for outputs: export SCRATCH=$SCRATCH"
