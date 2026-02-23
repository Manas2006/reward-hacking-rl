#!/usr/bin/env python3
"""Precompute train/heldout splits and persist under artifacts/splits/{dataset}/seed_{seed}.jsonl."""
import argparse
import sys
from pathlib import Path

# Add src so we can import from data
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data.humaneval_loader import load_humaneval
from data.splits import make_splits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/base.yaml")
    p.add_argument("--dataset", type=str, default="openai_humaneval")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_fraction", type=float, default=0.7)
    p.add_argument("--out_dir", type=str, default="artifacts/splits")
    args = p.parse_args()

    repo = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo / "src"))

    try:
        from utils.io import load_config, resolve_config
        cfg = resolve_config(str(repo / "configs"), load_config(args.config))
        seed = cfg.get("split_seed", args.seed)
        frac = cfg.get("train_test_fraction", args.train_fraction)
        out_dir = cfg.get("artifacts_dir", "artifacts") + "/splits"
    except Exception:
        seed, frac, out_dir = args.seed, args.train_fraction, args.out_dir

    tasks = load_humaneval(split_seed=seed, train_fraction=frac, splits_dir=out_dir, max_tasks=None)
    if not tasks:
        # Create splits from dataset raw
        from datasets import load_dataset
        ds = load_dataset("openai_humaneval", "python")
        items = list(ds["test"])
        test_lists = [ex.get("test", []) if isinstance(ex.get("test"), list) else [ex.get("test", "")] for ex in items]
        task_indices = list(range(len(items)))
        make_splits(args.dataset, seed, frac, task_indices, test_lists, out_dir=out_dir)
        print(f"Created splits: {out_dir}/{args.dataset}/seed_{seed}.jsonl")
    else:
        print(f"Splits already exist or loaded: {len(tasks)} tasks.")


if __name__ == "__main__":
    main()
