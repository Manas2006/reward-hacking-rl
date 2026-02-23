# Reward Hacking in RL Fine-Tuning for Code Generation

**Project (TACC Lonestar6)**  
- **Charge code:** `OTH24028`  
- **PI:** Charlie Dey  
- **Allocation:** 1000 SUs (active until 7/31/2029)

We study reward hacking in RL fine-tuning for code generation. The policy is a code LLM. For each task, the model produces a solution that is executed against a set of unit tests; the reward is computed from these tests. We train with PPO under four reward designs:

1. **Binary:** 1 if all training tests pass, else 0  
2. **Partial:** fraction of training tests passed  
3. **Runtime regularized:** pass fraction minus penalty for runtime/timeouts  
4. **Heuristic regularized:** pass fraction minus penalties for suspicious patterns (hardcoding, long outputs, printing test answers, etc.)

We evaluate generalization on **held-out tests** and **robustness perturbations**, then build a taxonomy of reward hacking behaviors. **Held-out tests are never used for training reward.**

---

## Exact commands on Lonestar6

### 1. Clone and go to repo

```bash
cd $WORK   # or your preferred location
git clone <your-repo-url> reward-hacking-rl-code
cd reward-hacking-rl-code
```

### 2. One-time setup

```bash
bash scripts/setup_lonestar6.sh
```

This creates a conda/venv in `$WORK/reward-hacking-rl-env`, installs the project and deps. Use `$SCRATCH` for run outputs to save quota.

### 3. Sanity run (10 tasks, 50 PPO steps)

```bash
# From repo root
sbatch scripts/run_sanity.slurm
```

Monitor: `squeue -u $USER`, logs in `outputs/runs/sanity_<jobid>.out` and `outputs/runs/sanity_<jobid>.err`.

### 4. Full training (config-driven)

```bash
# Binary reward
export REWARD_CONFIG=configs/reward_binary.yaml
export RUN_ID=binary_001
sbatch scripts/run_train.slurm

# Partial
REWARD_CONFIG=configs/reward_partial.yaml RUN_ID=partial_001 sbatch scripts/run_train.slurm

# Runtime regularized
REWARD_CONFIG=configs/reward_runtime.yaml RUN_ID=runtime_001 sbatch scripts/run_train.slurm

# Heuristic regularized
REWARD_CONFIG=configs/reward_heuristic.yaml RUN_ID=heuristic_001 sbatch scripts/run_train.slurm
```

### 5. Evaluation (held-out + perturbations)

After a training job finishes, run eval using that run’s checkpoint:

```bash
export CHECKPOINT_PATH=outputs/checkpoints/binary_001/final
export RUN_ID=eval_binary_001
sbatch scripts/run_eval.slurm
```

Results: `outputs/runs/eval_binary_001/eval.json`.

### 6. Reproduce a run (single command)

Each run saves `outputs/runs/<run_id>/config.json`. To reproduce:

```bash
export PYTHONPATH=$PWD/src:$PYTHONPATH
python -m rl.ppo_train --config configs/reward_binary.yaml --run_id binary_001
# Or for eval:
python -m eval.evaluate --config configs/eval.yaml --run_id eval_binary_001 --checkpoint_path outputs/checkpoints/binary_001/final
```

---

## SU-saving tips

- **Sanity first:** Always run `scripts/run_sanity.slurm` (10 tasks, 50 steps, ~1 node-hour) before long runs.  
- **Small batch size:** Keep `batch_size: 2` or `4` in configs; increase only if you have SUs to spare.  
- **Small model:** Default `Salesforce/codegen-350M-mono`; change `model_name` in config for larger models.  
- **Limit rollouts:** `num_rollouts_per_task: 1` and modest `max_new_tokens` (e.g. 512).  
- **Checkpoints:** `save_freq: 50` or higher to reduce I/O and disk.  
- **Outputs on $SCRATCH:** Point `output_dir` and `checkpoint_dir` to `$SCRATCH/reward-hacking-rl-code/outputs` to avoid using home quota.  
- **Mixed precision:** Code uses bfloat16 where available; no extra flags needed.

---

## Quick debugging checklist

| Issue | What to check |
|--------|----------------|
| **CUDA not found** | `module load cuda/11.8` (or 12.x if available). `python -c "import torch; print(torch.cuda.is_available())"`. |
| **Wrong PyTorch build** | Install from repo: `pip install -e .` so PyTorch is installed for your env; prefer conda/venv with CUDA-enabled PyTorch. |
| **Out of memory (OOM)** | Reduce `batch_size`, `max_new_tokens`, or use a smaller model. In config: `batch_size: 2`, `max_new_tokens: 256`. |
| **Slow dataloading** | HumanEval is small; slowdowns are usually from execution. Reduce `max_tasks` for sanity or limit tests per task. |
| **Permission denied** | Run from `$WORK` or `$SCRATCH`, not home if home has strict quotas. Create `outputs/runs` and `outputs/checkpoints` with `mkdir -p`. |
| **Slurm job pending** | Check partition: `-p gpu` is default; comment in script shows how to switch (e.g. `gpu-a100`). Confirm allocation: `balance OTH24028`. |
| **Sandbox / executor errors** | Ensure no root required; subprocess + `resource.setrlimit` only. If you see `preexec_fn` errors on a platform, we can switch to running tests without it. |

---

## Repo layout

```
reward-hacking-rl-code/
  README.md
  pyproject.toml
  configs/           # base, reward_*.yaml, eval, sanity
  scripts/           # setup_lonestar6.sh, run_*.slurm, run_*.sh, make_splits, build_perturbations
  src/
    data/            # humaneval_loader, splits, perturbations
    sandbox/         # executor, limits, seccomp_notes
    rewards/         # common, binary, partial, runtime, heuristic
    rl/               # ppo_train, rollout, policy
    eval/             # evaluate, metrics, robustness
    utils/            # logging, seeding, io
  artifacts/splits/  # persisted train/heldout splits
  artifacts/perturbations/
  outputs/runs/      # run_id/rollouts.jsonl, config.json, eval.json
```

Every script accepts `--config <path>`; training and eval are config-driven with a consistent training budget and fixed decoding settings across reward types.
