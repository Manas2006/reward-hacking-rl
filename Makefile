# Reward hacking RL code — convenience targets for Lonestar6
# Use scripts/run_*.slurm for job submission.

PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)
export PYTHONPATH

.PHONY: setup sanity train eval splits perturbations help

setup:
	bash scripts/setup_lonestar6.sh

sanity: outputs/runs
	RUN_ID=sanity_make python -m rl.ppo_train --config configs/sanity.yaml --run_id sanity_make

train:
	@echo "Usage: REWARD_CONFIG=configs/reward_binary.yaml RUN_ID=myrun make train"
	@echo "Or: sbatch scripts/run_train.slurm (set REWARD_CONFIG and RUN_ID in env)"
	$(if $(REWARD_CONFIG),,$(error Set REWARD_CONFIG=configs/reward_*.yaml))
	RUN_ID=$(or $(RUN_ID),train_$(shell date +%Y%m%d_%H%M)) python -m rl.ppo_train --config $(REWARD_CONFIG) --run_id $(or $(RUN_ID),train_$(shell date +%Y%m%d_%H%M))

eval:
	@echo "Usage: CHECKPOINT_PATH=outputs/checkpoints/RUN_ID/final RUN_ID=eval_myrun make eval"
	$(if $(CHECKPOINT_PATH),,$(warning CHECKPOINT_PATH not set; using base model))
	RUN_ID=$(or $(RUN_ID),eval_$(shell date +%Y%m%d_%H%M)) python -m eval.evaluate --config configs/eval.yaml --run_id $(or $(RUN_ID),eval) $(if $(CHECKPOINT_PATH),--checkpoint_path $(CHECKPOINT_PATH))

splits:
	python scripts/make_splits.py --config configs/base.yaml

perturbations:
	python scripts/build_perturbations.py

outputs/runs:
	mkdir -p outputs/runs outputs/checkpoints artifacts/splits artifacts/perturbations

help:
	@echo "Targets: setup, sanity, train, eval, splits, perturbations"
	@echo "  make setup          - one-time env setup (conda/venv in WORK)"
	@echo "  make sanity         - 10 tasks, 50 PPO steps"
	@echo "  make train          - REWARD_CONFIG=... RUN_ID=... make train"
	@echo "  make eval           - CHECKPOINT_PATH=... RUN_ID=... make eval"
	@echo "  make splits         - precompute train/heldout splits"
	@echo "  make perturbations - write perturbation metadata"
