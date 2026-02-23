#!/usr/bin/env python3
"""Build and optionally persist perturbation metadata for eval. Perturbations are applied at eval time."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data.humaneval_loader import load_humaneval
from data.perturbations import build_perturbations, SUITES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suites", type=str, nargs="+", default=list(SUITES.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="artifacts/perturbations")
    p.add_argument("--max_tasks", type=int, default=5)
    args = p.parse_args()

    repo = Path(__file__).resolve().parent.parent
    tasks = load_humaneval(split_seed=args.seed, train_fraction=0.7, splits_dir="artifacts/splits", max_tasks=args.max_tasks)
    out_path = Path(args.out_dir) / "suites_meta.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"suites": args.suites, "seed": args.seed, "num_tasks_sampled": len(tasks)}
    with open(out_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Wrote {out_path}. Perturbations applied at eval time via config perturbation_suites.")


if __name__ == "__main__":
    main()
