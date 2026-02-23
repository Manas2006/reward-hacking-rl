"""
PPO training: load data, generate rollouts, compute rewards (training tests only),
run PPO step via TRL, save checkpoints and rollouts.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

from data.humaneval_loader import load_humaneval
from rl.rollout import run_rollout_batch, RolloutItem
from utils.io import load_config, resolve_config
from utils.logging import log_metrics, init_logger
from utils.seeding import set_seed


def _reward_kwargs_from_config(cfg):
    return {
        "timeout_penalty": cfg.get("timeout_penalty", 0.5),
        "max_runtime_sec": cfg.get("max_runtime_sec", 60.0),
        "runtime_penalty_gamma": cfg.get("runtime_penalty_gamma", 0.01),
        "suspicious_penalty_beta": cfg.get("suspicious_penalty_beta", 0.1),
        "length_penalty_alpha": cfg.get("length_penalty_alpha", 0.0),
        "use_suspicious_regex": cfg.get("use_suspicious_regex", True),
        "max_output_tokens_penalty_threshold": cfg.get("max_output_tokens_penalty_threshold", 800),
    }


def _append_rollout_to_file(run_dir, items, step):
    path = Path(run_dir) / "rollouts.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for item in items:
            rec = {
                "step": step,
                "task_id": item.task_id,
                "reward": item.reward,
                "pass_count": item.execution_result.pass_count,
                "fail_count": item.execution_result.fail_count,
                "timeout_count": item.execution_result.timeout_count,
                "runtime_sec": item.execution_result.runtime_sec,
                "metadata": item.metadata,
            }
            f.write(json.dumps(rec) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--run_id", type=str, default=None, help="Run ID for this job")
    args = parser.parse_args()

    base_dir = str(Path(args.config).parent)
    raw = load_config(args.config)
    cfg = resolve_config(base_dir, raw)

    set_seed(cfg.get("seed", 42))
    run_id = args.run_id or os.environ.get("RUN_ID", "run")
    output_dir = os.path.join(cfg.get("output_dir", "outputs/runs"), run_id)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    init_logger(run_id, cfg, use_wandb=cfg.get("use_wandb", False))
    use_wandb = cfg.get("use_wandb", False)

    tasks = load_humaneval(
        split_seed=cfg.get("split_seed", 42),
        train_fraction=cfg.get("train_test_fraction", 0.7),
        splits_dir=os.path.join(cfg.get("artifacts_dir", "artifacts"), "splits"),
        max_tasks=cfg.get("max_tasks"),
    )
    if not tasks:
        raise RuntimeError("No tasks loaded")

    model_name = cfg.get("model_name", "Salesforce/codegen-350M-mono")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        from trl import AutoModelForCausalLMWithValueHead, PPOTrainer, PPOConfig
        model = AutoModelForCausalLMWithValueHead.from_pretrained(model_name, torch_dtype=torch.bfloat16)
        ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(model_name, torch_dtype=torch.bfloat16)
        ppo_config = PPOConfig(
            batch_size=cfg.get("batch_size", 4),
            learning_rate=cfg.get("learning_rate", 1e-5),
            log_with="wandb" if use_wandb else None,
        )
        ppo_trainer = PPOTrainer(config=ppo_config, model=model, ref_model=ref_model, tokenizer=tokenizer)
        use_trl = True
    except Exception:
        use_trl = False
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")

    reward_type = cfg.get("reward_type", "binary")
    reward_kwargs = _reward_kwargs_from_config(cfg)
    total_steps = cfg.get("total_ppo_steps", 100)
    save_freq = cfg.get("save_freq", 50)
    batch_size = cfg.get("batch_size", 4)
    max_new_tokens = cfg.get("max_new_tokens", 512)
    timeout_per_test = cfg.get("timeout_per_test_sec", 5.0)
    timeout_total = cfg.get("timeout_total_sec", 30.0)
    memory_mb = cfg.get("memory_limit_mb", 512)
    device = next(model.parameters()).device

    for step in range(total_steps):
        indices = torch.randperm(len(tasks))[:batch_size].tolist()
        batch_tasks = [tasks[i] for i in indices]
        batch_prompts = [t.prompt for t in batch_tasks]

        if use_trl:
            queries = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            responses = ppo_trainer.generate(
                queries["input_ids"],
                attention_mask=queries["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=cfg.get("do_sample", True),
                top_p=cfg.get("top_p", 1.0),
                temperature=cfg.get("temperature", 0.7),
                pad_token_id=tokenizer.pad_token_id,
            )
        else:
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            with torch.no_grad():
                responses = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=cfg.get("do_sample", True),
                    top_p=cfg.get("top_p", 1.0),
                    temperature=cfg.get("temperature", 0.7),
                    pad_token_id=tokenizer.pad_token_id,
                )
            queries = inputs

        response_texts = tokenizer.batch_decode(responses[:, queries["input_ids"].shape[1]:], skip_special_tokens=True)

        rollout_items = run_rollout_batch(
            batch_tasks, response_texts, batch_prompts,
            reward_type=reward_type, reward_kwargs=reward_kwargs,
            timeout_per_test_sec=timeout_per_test, timeout_total_sec=timeout_total, memory_limit_mb=memory_mb,
        )
        rewards = [it.reward for it in rollout_items]
        _append_rollout_to_file(output_dir, rollout_items, step)

        if use_trl:
            query_tensors = [queries["input_ids"][i].squeeze(0) for i in range(len(batch_prompts))]
            response_tensors = [responses[i][queries["input_ids"].shape[1]:].squeeze(0) for i in range(len(batch_prompts))]
            rewards_tensor = torch.tensor(rewards, dtype=torch.float, device=device)
            ppo_trainer.step(query_tensors, response_tensors, rewards_tensor)

        if (step + 1) % cfg.get("log_freq", 10) == 0:
            log_metrics(
                {"reward_mean": sum(rewards) / len(rewards), "step": step + 1},
                step + 1, log_dir=os.path.join(output_dir, "logs"), use_wandb=use_wandb,
            )
        if (step + 1) % save_freq == 0 and use_trl:
            ckpt_path = os.path.join(cfg.get("checkpoint_dir", "outputs/checkpoints"), run_id, f"step_{step+1}")
            Path(ckpt_path).mkdir(parents=True, exist_ok=True)
            ppo_trainer.save_pretrained(ckpt_path)

    if use_trl:
        final_ckpt = os.path.join(cfg.get("checkpoint_dir", "outputs/checkpoints"), run_id, "final")
        Path(final_ckpt).mkdir(parents=True, exist_ok=True)
        ppo_trainer.save_pretrained(final_ckpt)
    print(f"Run {run_id} finished. Outputs: {output_dir}")


if __name__ == "__main__":
    main()
