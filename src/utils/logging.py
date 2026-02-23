"""Local and optional WandB logging."""
from __future__ import annotations

import json
import os
from pathlib import Path


def log_metrics(metrics: dict, step: int, log_dir: str | None = None, use_wandb: bool = False) -> None:
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        path = Path(log_dir) / "metrics.jsonl"
        with open(path, "a") as f:
            f.write(json.dumps({"step": step, **metrics}) + "\n")
    if use_wandb:
        try:
            import wandb
            wandb.log(metrics, step=step)
        except Exception:
            pass


def init_logger(run_id: str, config: dict, use_wandb: bool = False, project: str = "reward-hacking-rl-code") -> None:
    if use_wandb:
        try:
            import wandb
            wandb.init(project=project, config=config, name=run_id)
        except Exception:
            pass
