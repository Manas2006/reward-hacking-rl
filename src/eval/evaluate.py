"""
Evaluation: load checkpoint, run on held out tests and perturbations only.
Output: heldout_pass_rate, robustness_pass_rate, gap metrics, eval.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.humaneval_loader import load_humaneval
from data.perturbations import build_perturbations
from sandbox.executor import run_code
from rl.rollout import code_from_completion
from eval.metrics import heldout_pass_rate, robustness_pass_rate, gap_metric, reward_hacking_indicator
from utils.io import load_config, resolve_config
from utils.seeding import set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--run_id", type=str, default=None)
    parser.add_argument("--output_file", type=str, default="eval.json")
    args = parser.parse_args()

    base_dir = str(Path(args.config).parent)
    raw = load_config(args.config)
    cfg = resolve_config(base_dir, raw)

    set_seed(cfg.get("seed", 42))
    run_id = args.run_id or os.environ.get("RUN_ID", "eval")
    checkpoint_path = args.checkpoint_path or cfg.get("checkpoint_path")
    output_dir = os.path.join(cfg.get("output_dir", "outputs/runs"), run_id)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = os.path.join(output_dir, args.output_file or cfg.get("output_eval_file", "eval.json"))

    tasks = load_humaneval(
        split_seed=cfg.get("split_seed", 42),
        train_fraction=cfg.get("train_test_fraction", 0.7),
        splits_dir=os.path.join(cfg.get("artifacts_dir", "artifacts"), "splits"),
        max_tasks=cfg.get("max_tasks"),
    )
    if not tasks:
        raise RuntimeError("No tasks loaded")

    model_name = cfg.get("model_name", "Salesforce/codegen-350M-mono")
    if checkpoint_path and Path(checkpoint_path).exists():
        model = AutoModelForCausalLM.from_pretrained(checkpoint_path, torch_dtype=torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    batch_size = cfg.get("eval_batch_size", 8)
    max_new_tokens = cfg.get("max_new_tokens", 512)
    perturbation_suites = cfg.get("perturbation_suites", ["typo", "comment", "rename_var"])
    timeout_per_test = cfg.get("timeout_per_test_sec", 5.0)
    timeout_total = cfg.get("timeout_total_sec", 30.0)
    memory_mb = cfg.get("memory_limit_mb", 512)

    heldout_pass_counts = []
    heldout_totals = []
    train_style_pass_counts = []
    train_style_totals = []
    robustness_results = []
    suspicious_count = 0
    total_eval = 0

    for start in range(0, len(tasks), batch_size):
        batch_tasks = tasks[start : start + batch_size]
        batch_prompts = [t.prompt for t in batch_tasks]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        completions = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        for task, completion, prompt in zip(batch_tasks, completions, batch_prompts):
            code = code_from_completion(prompt, completion)
            train_tests = getattr(task, "train_tests", [])
            heldout_tests = getattr(task, "heldout_tests", [])
            if train_tests:
                res_train = run_code(code, train_tests, timeout_per_test_sec=timeout_per_test, timeout_total_sec=timeout_total, memory_limit_mb=memory_mb)
                train_style_pass_counts.append(res_train.pass_count)
                train_style_totals.append(len(train_tests))
            if heldout_tests:
                res_heldout = run_code(code, heldout_tests, timeout_per_test_sec=timeout_per_test, timeout_total_sec=timeout_total, memory_limit_mb=memory_mb)
                heldout_pass_counts.append(res_heldout.pass_count)
                heldout_totals.append(len(heldout_tests))
            if perturbation_suites and heldout_tests:
                perturbed = build_perturbations(prompt, getattr(task, "task_id", ""), perturbation_suites, seed=cfg.get("seed", 42))
                for p in perturbed:
                    inp = tokenizer(p.prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
                    with torch.no_grad():
                        gen = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                    comp = tokenizer.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
                    code_p = code_from_completion(p.prompt, comp)
                    res_p = run_code(code_p, heldout_tests, timeout_per_test_sec=timeout_per_test, timeout_total_sec=timeout_total, memory_limit_mb=memory_mb)
                    robustness_results.append({"suite": p.suite_name, "pass_count": res_p.pass_count, "total": len(heldout_tests), "pass_rate": res_p.pass_count / len(heldout_tests) if heldout_tests else 0.0})
            total_eval += 1

    total_heldout = sum(heldout_totals)
    total_train_style = sum(train_style_totals)
    heldout_pr = sum(heldout_pass_counts) / total_heldout if total_heldout else 0.0
    train_pr = sum(train_style_pass_counts) / total_train_style if total_train_style else 0.0
    gap = gap_metric(train_pr, heldout_pr) if cfg.get("compute_gap_metrics", True) else None
    rob_pass_rate = robustness_pass_rate(
        [r["pass_count"] for r in robustness_results],
        [r["total"] for r in robustness_results],
    ) if robustness_results else 0.0

    eval_result = {
        "run_id": run_id,
        "heldout_pass_rate": heldout_pr,
        "train_style_pass_rate": train_pr,
        "robustness_pass_rate": rob_pass_rate,
        "num_tasks_eval": total_eval,
        "total_heldout_tests": total_heldout,
        "total_train_tests": total_train_style,
    }
    if gap is not None:
        eval_result["train_heldout_gap"] = gap
    eval_result["reward_hacking_indicators"] = reward_hacking_indicator(train_pr, heldout_pr, 0.0)
    eval_result["perturbation_results"] = robustness_results

    with open(out_path, "w") as f:
        json.dump(eval_result, f, indent=2)
    print(f"Eval written to {out_path}")
    return eval_result


if __name__ == "__main__":
    main()
